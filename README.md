# AI Research Assistant

> **RAG + Multi-Agent System** — Autonomous academic research pipeline powered by LangGraph, LlamaIndex, Qdrant, and GPT-4o.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1-orange.svg)](https://github.com/langchain-ai/langgraph)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.9-red.svg)](https://qdrant.tech)
[![Redis](https://img.shields.io/badge/Redis-7.x-CC0000.svg)](https://redis.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://docs.docker.com/compose/)

---

## What It Does

1. User enters a research topic **or** uploads a PDF paper
2. **Retrieval Agent** searches arXiv + Semantic Scholar simultaneously
3. **Analysis Agent** (GPT-4o) extracts methodology, findings, limitations, and gaps
4. **Report Agent** (GPT-4o) generates a structured 7-section markdown report
5. Report is cached in Redis for sub-second repeated queries

---

## Architecture

```
User → [Streamlit Frontend]
         → POST /api/v1/research
           → [FastAPI] → [Redis Cache Check]
                         Cache MISS → [LangGraph Pipeline]
                                        Node 1: Retrieval Agent → arXiv + Semantic Scholar + Qdrant
                                        Node 2: Analysis Agent  → GPT-4o
                                        Node 3: Report Agent    → GPT-4o
                                      → Redis (store) → Response
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | Streamlit |
| API | FastAPI + Uvicorn |
| Orchestration | LangGraph |
| RAG | LlamaIndex + PyMuPDF |
| Vector DB | Qdrant |
| Cache | Redis 7.x |
| LLM | OpenAI GPT-4o (+ Claude fallback) |
| External APIs | arXiv, Semantic Scholar |
| Deploy | Docker + Render |

---

## Local Setup

### Prerequisites
- Python 3.11+
- Docker Desktop running

### 1. Clone and configure
```bash
git clone https://github.com/yourusername/rai-system.git
cd rai-system
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 2. Start infrastructure
```bash
docker compose up -d
# Qdrant → http://localhost:6333
# Redis  → localhost:6379
```

### 3. Install dependencies and run API
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 4. Check health
```bash
curl http://localhost:8000/api/v1/health
```

API docs: http://localhost:8000/docs

---

## Build Progress

### Week 1 — Core Pipeline

| Day | Task | Status |
|-----|------|--------|
| Day 1 | Project setup, FastAPI skeleton, Docker infra | ✅ Done |
| Day 2 | arXiv service | 🔲 |
| Day 3 | Semantic Scholar service | 🔲 |
| Day 4 | Embeddings + Qdrant | 🔲 |
| Day 5 | Hybrid retrieval + reranking | 🔲 |
| Day 6 | FastAPI research endpoint | 🔲 |
| Day 7 | Week 1 review + buffer | 🔲 |

### Week 2 — Agent System (Jun 8-14) 🔲
### Week 3 — Frontend + Polish (Jun 15-21) 🔲
### Week 4 — Deploy + Document (Jun 22-28) 🔲

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Infrastructure health check |
| `POST` | `/api/v1/research` | Trigger research pipeline |
| `POST` | `/api/v1/upload` | Upload and process a PDF |
| `GET` | `/api/v1/status/{job_id}` | Poll job status |
| `GET` | `/api/v1/report/{job_id}` | Get completed report |

---

## License
MIT — Author: Soham Lamb
