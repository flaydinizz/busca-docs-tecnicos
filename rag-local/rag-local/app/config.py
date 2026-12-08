"""Configuração central. Tudo pode ser sobrescrito por variável de ambiente."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
INBOX = Path(os.getenv("RAG_INBOX", BASE / "inbox"))   # PDFs entram aqui (subpasta = "tipo")
DATA = Path(os.getenv("RAG_DATA", BASE / "data"))
DATA.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA / "state.db"                             # fila + índice de palavras (FTS5)

# --- Qdrant (vetores) ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("RAG_COLLECTION", "docs")

# --- Embeddings ---
# bge-m3: 1024 dims, melhor qualidade. Alternativa leve: intfloat/multilingual-e5-small (384 dims,
# com QUERY_PREFIX="query: " e PASSAGE_PREFIX="passage: ").
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))
EMBED_DEVICE_INGEST = os.getenv("EMBED_DEVICE_INGEST", "auto")  # auto = GPU se existir
EMBED_DEVICE_API = os.getenv("EMBED_DEVICE_API", "cpu")         # CPU deixa a VRAM para a LLM
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "16"))               # reduza para 8 se faltar VRAM
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "")
PASSAGE_PREFIX = os.getenv("PASSAGE_PREFIX", "")

# --- OCR e extração ---
OCR_LANG = os.getenv("OCR_LANG", "por")
OCR_DPI = int(os.getenv("OCR_DPI", "300"))
OCR_WORKERS = int(os.getenv("OCR_WORKERS", "4"))        # i5 9600 tem 6 núcleos
MIN_TEXT_CHARS = int(os.getenv("MIN_TEXT_CHARS", "40")) # página com menos texto que isso vai para OCR

# --- Chunking (em palavras; nunca cruza páginas, para citar a página certa) ---
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "280"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))

# --- Busca e resposta ---
CANDIDATES = int(os.getenv("CANDIDATES", "40"))         # candidatos por método (vetor e palavra)
TOP_K_CONTEXT = int(os.getenv("TOP_K_CONTEXT", "5"))    # trechos enviados à LLM
RERANK = os.getenv("RERANK", "0") == "1"                # reranker em CPU é lento; teste na etapa 4
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
