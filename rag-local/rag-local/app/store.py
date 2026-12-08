"""Acesso a SQLite (fila + FTS5), Qdrant e modelo de embeddings."""
import sqlite3
import threading
import uuid

from qdrant_client import QdrantClient, models

from . import config


def connect(init: bool = True) -> sqlite3.Connection:
    con = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    if init:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents(
              id TEXT PRIMARY KEY,                 -- sha256 do arquivo
              path TEXT NOT NULL,
              title TEXT,
              kind TEXT,                           -- primeira subpasta dentro de inbox/
              status TEXT NOT NULL DEFAULT 'pending',  -- pending | processing | done | error
              pages INTEGER DEFAULT 0,
              ocr_pages INTEGER DEFAULT 0,
              chunks INTEGER DEFAULT 0,
              error TEXT,
              updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS seen_files(
              path TEXT PRIMARY KEY, size INTEGER, mtime REAL, doc_id TEXT
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
              text, doc_id UNINDEXED, page UNINDEXED, point_id UNINDEXED,
              tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
    return con


def qdrant() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, timeout=60)


def ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(config.COLLECTION):
        return
    client.create_collection(
        config.COLLECTION,
        vectors_config=models.VectorParams(size=config.EMBED_DIM, distance=models.Distance.COSINE),
        # int8 reduz ~4x a RAM dos vetores, com pouca perda de qualidade (importante para 1000 arquivos)
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, quantile=0.99, always_ram=True
            )
        ),
    )
    client.create_payload_index(config.COLLECTION, "doc_id", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(config.COLLECTION, "kind", models.PayloadSchemaType.KEYWORD)


def point_id(doc_id: str, page: int, idx: int) -> str:
    """ID determinístico: reprocessar o mesmo arquivo sobrescreve, nunca duplica."""
    return str(uuid.uuid5(uuid.UUID(hex=doc_id[:32]), f"{page}-{idx}"))


_model = None
_lock = threading.Lock()


def _get_model(device: str):
    global _model
    with _lock:
        if _model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = SentenceTransformer(config.EMBED_MODEL, device=device)
            _model.max_seq_length = 512
            if device == "cuda":
                _model.half()  # fp16: metade da VRAM
    return _model


def embed(texts: list[str], device: str, query: bool = False) -> list[list[float]]:
    prefix = config.QUERY_PREFIX if query else config.PASSAGE_PREFIX
    vecs = _get_model(device).encode(
        [prefix + t for t in texts],
        batch_size=config.EMBED_BATCH,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vecs.tolist()
