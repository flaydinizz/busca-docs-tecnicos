"""API + interface. Rodar: uvicorn app.server:app --host 0.0.0.0 --port 8000"""
import json
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import config, search, store

SYSTEM = (
    "Você é um assistente de pesquisa técnica. Responda em português do Brasil usando SOMENTE os "
    "trechos numerados fornecidos. Cite as fontes no texto como [1], [2]. Se os trechos não "
    "trouxerem a resposta, diga exatamente: 'Não encontrei essa informação nos documentos.' "
    "Não invente dados, números, autores ou referências."
)


@asynccontextmanager
async def lifespan(_app):
    store.embed(["aquecimento"], config.EMBED_DEVICE_API, query=True)  # carrega o modelo uma vez
    yield


app = FastAPI(title="Busca em documentos técnicos", lifespan=lifespan)


class Query(BaseModel):
    query: str
    kind: str | None = None
    top_k: int = config.TOP_K_CONTEXT


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def index():
    return FileResponse(config.BASE / "ui" / "index.html")


@app.get("/api/stats")
def stats():
    con = store.connect(init=False)
    by_status = {r["status"]: r["n"] for r in con.execute(
        "SELECT status, COUNT(*) n FROM documents GROUP BY status")}
    kinds = [r["kind"] for r in con.execute(
        "SELECT DISTINCT kind FROM documents WHERE status='done' ORDER BY kind")]
    return {"status": by_status, "kinds": kinds, "model": config.OLLAMA_MODEL}


@app.post("/api/search")
def api_search(q: Query):
    return {"results": search.search(q.query, min(max(q.top_k, 1), 20), q.kind)}


@app.post("/api/ask")
def api_ask(q: Query):
    results = search.search(q.query, min(max(q.top_k, 1), 10), q.kind)

    def stream():
        yield sse("sources", results)
        if not results:
            yield sse("token", "Não encontrei essa informação nos documentos.")
            yield sse("done", True)
            return
        context = "\n\n".join(f"[{r['n']}] ({r['title']}, p. {r['page']})\n{r['text']}" for r in results)
        body = {
            "model": config.OLLAMA_MODEL,
            "stream": True,
            "options": {"temperature": 0.1, "num_ctx": 4096},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Trechos:\n\n{context}\n\nPergunta: {q.query}"},
            ],
        }
        try:
            with httpx.stream("POST", f"{config.OLLAMA_URL}/api/chat", json=body,
                              timeout=httpx.Timeout(300, connect=5)) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    d = json.loads(line)
                    tok = d.get("message", {}).get("content", "")
                    if tok:
                        yield sse("token", tok)
                    if d.get("done"):
                        break
        except Exception as e:  # noqa: BLE001
            yield sse("error", f"Não foi possível falar com o Ollama ({e}). Os trechos acima continuam válidos.")
        yield sse("done", True)

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/pdf/{doc_id}")
def api_pdf(doc_id: str):
    con = store.connect(init=False)
    r = con.execute("SELECT path FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if not r or not Path(r["path"]).exists():
        raise HTTPException(404, "PDF não encontrado")
    return FileResponse(r["path"], media_type="application/pdf")
