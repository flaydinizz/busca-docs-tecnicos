"""Worker de ingestão.

    python -m app.ingest --once            # processa tudo que estiver pendente e sai
    python -m app.ingest --watch           # fica de olho na pasta inbox/ (novos PDFs entram sozinhos)
    python -m app.ingest --once --retry-errors

Fila em SQLite: se cair no meio, na próxima execução retoma de onde parou.
"""
import argparse
import hashlib
import logging
import re
import time
from pathlib import Path

from qdrant_client import models

from . import config, extract, store

log = logging.getLogger("ingest")
BATCH = 128


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # "agri-\ncultura" -> "agricultura"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_page(text: str) -> list[str]:
    words = text.split()
    if len(words) < 8:                              # número de página, título solto etc.
        return []
    size, step = config.CHUNK_WORDS, config.CHUNK_WORDS - config.CHUNK_OVERLAP
    out, s = [], 0
    while True:
        out.append(" ".join(words[s : s + size]))
        if s + size >= len(words):
            break
        s += step
    return out


def remove_doc(con, qd, doc_id: str) -> None:
    qd.delete(
        config.COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
        ),
    )
    con.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
    con.commit()


def scan(con) -> int:
    """Registra PDFs novos na fila. Só recalcula o hash se tamanho/data mudaram."""
    found = 0
    for p in sorted(config.INBOX.rglob("*")):
        if not p.is_file() or p.suffix.lower() != ".pdf":
            continue
        st = p.stat()
        if time.time() - st.st_mtime < 10:         # ainda sendo copiado
            continue
        seen = con.execute("SELECT size, mtime FROM seen_files WHERE path = ?", (str(p),)).fetchone()
        if seen and seen["size"] == st.st_size and seen["mtime"] == st.st_mtime:
            continue
        doc_id = sha256(p)
        parts = p.relative_to(config.INBOX).parts
        kind = parts[0] if len(parts) > 1 else "geral"
        title = p.stem.replace("_", " ").strip()
        cur = con.execute(
            "INSERT INTO documents(id, path, title, kind) VALUES (?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET path = excluded.path",
            (doc_id, str(p), title, kind),
        )
        con.execute(
            "INSERT OR REPLACE INTO seen_files(path, size, mtime, doc_id) VALUES (?,?,?,?)",
            (str(p), st.st_size, st.st_mtime, doc_id),
        )
        con.commit()
        found += cur.rowcount > 0
    return found


def recover(con, qd) -> None:
    """Documentos que ficaram 'processing' (queda de energia, Ctrl+C) voltam para a fila, limpos."""
    for r in con.execute("SELECT id FROM documents WHERE status = 'processing'").fetchall():
        log.warning("Retomando documento interrompido: %s", r["id"][:10])
        remove_doc(con, qd, r["id"])
        con.execute("UPDATE documents SET status = 'pending' WHERE id = ?", (r["id"],))
    con.commit()


def process(con, qd, row) -> None:
    doc_id, path = row["id"], Path(row["path"])
    t0 = time.time()
    log.info("Processando: %s", path.name)
    con.execute(
        "UPDATE documents SET status='processing', error=NULL, updated_at=CURRENT_TIMESTAMP WHERE id=?",
        (doc_id,),
    )
    con.commit()
    try:
        pages, n_ocr = extract.extract_pdf(path)
        records = []                                # (pagina, indice, texto)
        for num, raw in pages:
            for i, c in enumerate(chunk_page(clean(raw))):
                records.append((num, i, c))
        if not records:
            raise RuntimeError("nenhum texto extraído (PDF vazio ou OCR falhou)")

        for s in range(0, len(records), BATCH):
            part = records[s : s + BATCH]
            vecs = store.embed([r[2] for r in part], config.EMBED_DEVICE_INGEST)
            points, rows = [], []
            for (num, i, text), vec in zip(part, vecs):
                pid = store.point_id(doc_id, num, i)
                payload = {"doc_id": doc_id, "kind": row["kind"], "page": num, "text": text}
                points.append(models.PointStruct(id=pid, vector=vec, payload=payload))
                rows.append((text, doc_id, num, pid))
            qd.upsert(config.COLLECTION, points=points, wait=True)
            con.executemany(
                "INSERT INTO chunks_fts(text, doc_id, page, point_id) VALUES (?,?,?,?)", rows
            )

        con.execute(
            "UPDATE documents SET status='done', pages=?, ocr_pages=?, chunks=?, "
            "updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (len(pages), n_ocr, len(records), doc_id),
        )
        con.commit()
        log.info("  ok: %d páginas (%d com OCR), %d trechos, %.0fs", len(pages), n_ocr, len(records), time.time() - t0)
    except Exception as e:  # noqa: BLE001 - qualquer falha deve marcar o doc e seguir a fila
        con.rollback()
        remove_doc(con, qd, doc_id)                 # não deixa pedaços órfãos
        con.execute(
            "UPDATE documents SET status='error', error=?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (str(e)[:500], doc_id),
        )
        con.commit()
        log.error("  ERRO em %s: %s", path.name, e)


def summary(con) -> str:
    rows = con.execute("SELECT status, COUNT(*) n FROM documents GROUP BY status").fetchall()
    return ", ".join(f"{r['status']}={r['n']}" for r in rows) or "nenhum documento"


def run(watch: bool, retry_errors: bool, poll: int = 30) -> None:
    con = store.connect()
    qd = store.qdrant()
    store.ensure_collection(qd)
    recover(con, qd)
    if retry_errors:
        con.execute("UPDATE documents SET status='pending' WHERE status='error'")
        con.commit()
    while True:
        new = scan(con)
        if new:
            log.info("%d arquivo(s) novo(s) na fila", new)
        while True:
            row = con.execute(
                "SELECT * FROM documents WHERE status='pending' ORDER BY path LIMIT 1"
            ).fetchone()
            if not row:
                break
            process(con, qd, row)
        log.info("Situação: %s", summary(con))
        if not watch:
            break
        time.sleep(poll)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--once", action="store_true", help="processa a fila e sai (padrão)")
    g.add_argument("--watch", action="store_true", help="fica monitorando a pasta inbox/")
    ap.add_argument("--retry-errors", action="store_true", help="recoloca documentos com erro na fila")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(watch=a.watch, retry_errors=a.retry_errors)
