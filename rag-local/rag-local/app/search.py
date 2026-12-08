"""Busca híbrida: vetores (Qdrant) + palavras (FTS5/BM25), fundidos por RRF."""
import re

from qdrant_client import models

from . import config, store

STOP = {
    "de", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas", "um", "uma", "para", "por",
    "com", "que", "os", "as", "ao", "se", "como", "qual", "quais", "sobre", "foi", "ser", "sao",
}
_qd = None
_reranker = None


def _client():
    global _qd
    if _qd is None:
        _qd = store.qdrant()
    return _qd


def dense_search(vec, n, kind=None):
    flt = None
    if kind:
        flt = models.Filter(must=[models.FieldCondition(key="kind", match=models.MatchValue(value=kind))])
    res = _client().query_points(
        config.COLLECTION, query=vec, limit=n, query_filter=flt, with_payload=True
    ).points
    return [(str(p.id), p.payload) for p in res]


def fts_search(con, query, n, kind=None):
    toks = [t for t in re.findall(r"\w{2,}", query.lower()) if t not in STOP][:24]
    if not toks:
        return []
    match = " OR ".join(f'"{t}"' for t in toks)
    sql = (
        "SELECT f.point_id, f.doc_id, f.page, f.text FROM chunks_fts f "
        "JOIN documents d ON d.id = f.doc_id WHERE chunks_fts MATCH ? "
    )
    args = [match]
    if kind:
        sql += "AND d.kind = ? "
        args.append(kind)
    sql += "ORDER BY bm25(chunks_fts) LIMIT ?"
    args.append(n)
    return [
        (r["point_id"], {"doc_id": r["doc_id"], "page": int(r["page"]), "text": r["text"]})
        for r in con.execute(sql, args).fetchall()
    ]


def _rerank(query, items, top_k):
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=512)
    scores = _reranker.predict([(query, it["text"]) for it in items])
    for it, s in zip(items, scores):
        it["score"] = float(s)
    return sorted(items, key=lambda x: x["score"], reverse=True)[:top_k]


def search(query: str, top_k: int = config.TOP_K_CONTEXT, kind: str | None = None) -> list[dict]:
    vec = store.embed([query], config.EMBED_DEVICE_API, query=True)[0]
    con = store.connect(init=False)
    dense = dense_search(vec, config.CANDIDATES, kind)
    lexical = fts_search(con, query, config.CANDIDATES, kind)

    score: dict[str, float] = {}
    data: dict[str, dict] = {}
    for lst in (dense, lexical):
        for rank, (pid, pl) in enumerate(lst):
            score[pid] = score.get(pid, 0.0) + 1.0 / (60 + rank)   # RRF
            data.setdefault(pid, pl)

    pool = 20 if config.RERANK else top_k
    best = sorted(score, key=score.get, reverse=True)[:pool]
    ids = {data[p]["doc_id"] for p in best}
    meta = {}
    if ids:
        q = ",".join("?" * len(ids))
        for r in con.execute(f"SELECT id, title, kind FROM documents WHERE id IN ({q})", list(ids)):
            meta[r["id"]] = r

    items = []
    for pid in best:
        d = data[pid]
        m = meta.get(d["doc_id"])
        items.append({
            "doc_id": d["doc_id"],
            "title": m["title"] if m else "(documento removido)",
            "kind": m["kind"] if m else "",
            "page": d["page"],
            "text": d["text"],
            "score": round(score[pid], 5),
        })
    if config.RERANK and items:
        items = _rerank(query, items, top_k)
    for i, it in enumerate(items, start=1):
        it["n"] = i
    return items
