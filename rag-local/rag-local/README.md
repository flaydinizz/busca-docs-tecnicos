# Busca local em documentos técnicos (RAG)

PDFs de teses e pesquisas entram em `inbox/`, o worker lê (com OCR quando precisa), indexa, e uma
interface web responde perguntas em linguagem natural citando arquivo e página. Tudo roda na sua máquina.

## Como rodar (Etapa 0 + 1 + 2 + 3)

```bash
# 1) Dependências do sistema
#    Linux:   sudo apt install tesseract-ocr tesseract-ocr-por
#    Windows: instalar Tesseract (UB Mannheim) com o idioma Portuguese e colocar no PATH
# 2) Serviços
docker compose up -d                 # Qdrant (ou baixe o binário do Qdrant)
ollama pull qwen2.5:3b               # LLM que cabe nos 4 GB da 1650 Ti
# 3) Python 3.10+  (com GPU NVIDIA, instale antes o torch com CUDA: pytorch.org)
pip install -r requirements.txt
# 4) Coloque os PDFs em inbox/teses/, inbox/dissertacoes/ etc. (a subpasta vira o "tipo")
python -m app.ingest --once          # ou --watch para monitorar a pasta
# 5) Interface
uvicorn app.server:app --host 0.0.0.0 --port 8000   # abrir http://IP-DO-SERVIDOR:8000
```

Dicas: durante a ingestão feche o Ollama (ou deixe-o ocioso) para os embeddings usarem a VRAM;
se der "out of memory", use `EMBED_BATCH=8`. Para um modelo de embeddings mais leve:
`EMBED_MODEL=intfloat/multilingual-e5-small EMBED_DIM=384 QUERY_PREFIX="query: " PASSAGE_PREFIX="passage: "`
(apague a coleção ao trocar de modelo). Rede: sem login, use só em rede interna até a Etapa 6.

## Etapas do projeto

| # | Etapa | Entrega | Critério de "pronto" |
|---|-------|---------|----------------------|
| 0 | Ambiente | Tesseract, Qdrant, Ollama, Python | `ollama run qwen2.5:3b` responde; Qdrant em :6333 |
| 1 | Worker de ingestão | `app/ingest.py` (fila em SQLite, OCR só onde falta texto, retomada após queda, sem duplicar) | 50 PDFs com status `done`; reexecutar não duplica |
| 2 | Busca + API | `app/search.py`, `app/server.py` (vetor + palavra-chave, resposta em streaming) | Resposta com fonte em < 1 s para a busca; LLM começa a escrever em poucos segundos |
| 3 | Interface | `ui/index.html` (chat, fontes clicáveis, abre o PDF na página) | Uma pessoa não técnica consegue usar sem ajuda |
| 4 | Qualidade | Lista de ~30 perguntas reais com a página esperada; ajustar chunk, modelo, reranker (`RERANK=1`), prompt | Trecho certo no top 5 em pelo menos 80% das perguntas |
| 5 | Metadados | Ano, autor, área, programa (CSV ou extração da capa); filtros na interface | Filtrar por ano/tipo/área funciona |
| 6 | Escala e operação | 200 → 500 → 1000 arquivos; serviços automáticos (systemd/pm2), backup de `data/`, login, limite de usuários simultâneos | 1000 arquivos indexados, consulta estável, RAM abaixo de 12 GB |
| 7 | Evolução (opcional) | GPU de 12 GB, modelo 7-8B, perguntas comparativas entre documentos | Decidir com base nos resultados da Etapa 4 |

Entregues neste pacote: etapas 1, 2 e 3 (testadas com um embedder de teste, sem o modelo real).
A Etapa 4 é a mais importante: é ela que mostra se a qualidade nos seus documentos é suficiente.
