# AI Research Assistant

> **Autonomous RAG + Multi-Agent System** that retrieves, analyzes, and synthesizes academic research papers using LangGraph, LlamaIndex, Qdrant, and GPT-4o.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent%20Orchestration-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-red.svg)](https://qdrant.tech)
[![Redis](https://img.shields.io/badge/Redis-7.x-CC0000.svg)](https://redis.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B.svg)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://docs.docker.com/compose/)

---

## What It Does

1. User enters a research topic **or** uploads a PDF paper
2. **Retrieval Agent** searches arXiv + Semantic Scholar concurrently and stores results in Qdrant
3. **Analysis Agent** (GPT-4o) extracts methodology, key findings, limitations, and research gaps
4. **Report Agent** (GPT-4o) generates a structured 7-section markdown research report
5. Report is cached in Redis for sub-second repeated queries

---

## Architecture

```
User
  │
  ▼
[Streamlit UI]  ─── POST /api/v1/research ──►  [FastAPI]
                                                    │
                                          ┌─────────▼─────────┐
                                          │  Redis Cache Check │
                                          └─────────┬─────────┘
                                            MISS    │
                                          ┌─────────▼─────────────────────┐
                                          │       LangGraph Pipeline       │
                                          │                                │
                                          │  Node 1: Retrieval Agent       │
                                          │    ├── arXiv API               │
                                          │    ├── Semantic Scholar API     │
                                          │    └── Qdrant (embed + store)  │
                                          │                                │
                                          │  Node 2: Analysis Agent        │
                                          │    └── GPT-4o (structured JSON)│
                                          │                                │
                                          │  Node 3: Report Agent          │
                                          │    └── GPT-4o (7-section MD)   │
                                          └───────────────┬────────────────┘
                                                          │
                                          ┌───────────────▼────────────────┐
                                          │    Redis (store + cache)       │
                                          └───────────────┬────────────────┘
                                                          │
                                          ◄──── Report ───┘
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Frontend | Streamlit | Interactive UI with real-time agent status |
| API | FastAPI + Uvicorn | Async REST API, background tasks |
| Orchestration | LangGraph | Agent workflow state machine |
| RAG | LlamaIndex + PyMuPDF | PDF ingestion and text chunking |
| Vector DB | Qdrant | Embedding storage + semantic search |
| Cache | Redis 7.x | Job status, report storage, query cache |
| LLM Primary | OpenAI GPT-4o | Analysis + report generation |
| LLM Fallback | Anthropic Claude | Automatic failover if GPT-4o is down |
| External APIs | arXiv, Semantic Scholar | Free academic paper retrieval |
| Retrieval | BM25 + Cross-encoder | Hybrid keyword + semantic reranking |
| Deploy | Docker + Render | Containerized deployment |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/research` | Submit research topic → returns `job_id` |
| `POST` | `/api/v1/upload` | Upload PDF for analysis → returns `job_id` |
| `GET` | `/api/v1/status/{job_id}` | Poll pipeline status |
| `GET` | `/api/v1/report/{job_id}` | Retrieve completed report |
| `GET` | `/api/v1/health` | Infrastructure health check |

### Example: Research Request
```bash
curl -X POST http://localhost:8000/api/v1/research \
  -H "Content-Type: application/json" \
  -d '{"query": "transformer attention mechanisms", "max_papers": 5, "sources": ["arxiv", "semantic_scholar"]}'

# Response:
{"job_id": "abc-123", "status": "queued", "estimated_time": 60}
```

### Example: Poll Status
```bash
curl http://localhost:8000/api/v1/status/abc-123
# Response:
{"job_id": "abc-123", "status": "analysing", "current_step": "Analysis Agent", "elapsed_seconds": 12.3}
```

---

## Agent Workflow

### Node 1: Retrieval Agent
- Calls arXiv and Semantic Scholar APIs **concurrently** using `asyncio.gather`
- Deduplicates results by normalized title (handles hyphenation/punctuation differences)
- Generates OpenAI `text-embedding-3-small` embeddings for each paper
- Upserts to Qdrant collection `research_papers` (1536 dims, Cosine distance)
- Runs hybrid retrieval: **0.7 × semantic score + 0.3 × BM25 score**

### Node 2: Analysis Agent
- Takes top 3 papers as context
- Calls GPT-4o with `response_format={"type": "json_object"}`
- Extracts: methodology, key_findings, limitations, research_gaps, benchmarks
- **Automatic Claude fallback** if GPT-4o fails

### Node 3: Report Agent
- Generates structured 7-section markdown report using GPT-4o
- Validates all required sections are present
- Stores report in Redis (TTL: 2h) and caches normalized query (TTL: 1h)

---

## Local Setup

### Prerequisites
- Python 3.11+
- Docker Desktop
- OpenAI API key

### 1. Clone and configure
```bash
git clone https://github.com/SohamAI99/rai-system.git
cd rai-system
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Start infrastructure
```bash
docker compose up qdrant redis -d
# Qdrant dashboard: http://localhost:6333/dashboard
# Redis: localhost:6379
```

### 3. Run the API
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac / Linux
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 4. Run the Frontend
```bash
cd frontend
pip install -r requirements.txt
streamlit run app.py
# Opens automatically at http://localhost:8501
```

### 5. Full Docker stack (all services)
```bash
docker compose up --build
# API:      http://localhost:8000
# Frontend: http://localhost:8501
# Qdrant:   http://localhost:6333
```

### 6. Verify everything is healthy
```bash
curl http://localhost:8000/api/v1/health
```

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENAI_API_KEY` | ✅ | GPT-4o + embeddings |
| `ANTHROPIC_API_KEY` | ⬜ | Claude fallback (optional) |
| `QDRANT_HOST` | ✅ | Qdrant host (`localhost` or Docker service name) |
| `QDRANT_PORT` | ✅ | Qdrant REST port (default `6333`) |
| `REDIS_URL` | ✅ | Redis connection string (e.g. `redis://localhost:6379/0`) |
| `ENVIRONMENT` | ⬜ | `dev` or `prod` |
| `LOG_LEVEL` | ⬜ | `DEBUG`, `INFO`, `WARNING` (default `INFO`) |
| `BACKEND_URL` | ⬜ | Frontend → API URL (default `http://localhost:8000`) |

---

## Build Progress

| Week | Day | Task | Status |
|------|-----|------|--------|
| 1 | 1 | Project setup, FastAPI skeleton, Docker | ✅ |
| 1 | 2 | arXiv service + PaperChunk model | ✅ |
| 1 | 3 | Semantic Scholar + deduplication | ✅ |
| 1 | 4 | Embeddings (text-embedding-3-small) + Qdrant | ✅ |
| 1 | 5 | Hybrid retrieval (BM25 + semantic) + reranker | ✅ |
| 1 | 6 | FastAPI research endpoint + Redis cache | ✅ |
| 1 | 7 | Week 1 review + cleanup | ✅ |
| 2 | 8 | LangGraph setup (AgentState + graph skeleton) | ✅ |
| 2 | 9 | Retrieval Agent node | ✅ |
| 2 | 10 | Analysis Agent node (GPT-4o + Claude fallback) | ✅ |
| 2 | 11 | Report Agent node (7-section markdown) | ✅ |
| 2 | 12 | Error handling in graph | ✅ |
| 2 | 13 | Background jobs + status/report endpoints | ✅ |
| 2 | 14 | Week 2 review + cleanup | ✅ |
| 3 | 15-16 | Streamlit frontend (4 screens) | ✅ |
| 3 | 17 | PDF upload + PyMuPDF ingestion | ✅ |
| 3 | 18 | Redis semantic cache | ✅ |
| 3 | 19 | Rate limiting + input validation | ✅ |
| 3 | 20 | Report download + UI polish | ✅ |
| 3 | 21 | Week 3 review + cleanup | ✅ |
| 4 | 22 | Docker + docker-compose full stack | ✅ |
| 4 | 23-24 | Deploy to Render + Qdrant Cloud + Upstash | 🔲 |
| 4 | 25 | README complete | ✅ |
| 4 | 26 | Demo video | 🔲 |
| 4 | 27-28 | Final review + v1.0.0 tag | 🔲 |

---

## Future Roadmap (v2)
- GraphRAG with Neo4j for citation network analysis
- Cyber threat intelligence research layer
- User authentication and saved report history
- Real-time collaboration on research reports
- Multi-modal support (figures, tables extraction)
- Fine-tuned reranking model on academic papers

---

## License
MIT — Author: Soham Lamb
