# ── AI Research Assistant — FastAPI Backend Container ──────────────────────────
# Build:  docker build -t rai-api .
# Run:    docker run -p 8000:8000 --env-file .env rai-api
FROM python:3.11-slim

WORKDIR /app

# System dependencies:
#   libmupdf-dev  → PyMuPDF (PDF parsing)
#   curl          → healthcheck probe
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libmupdf-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies before copying source code
# (leverages Docker layer cache when only source changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY app/ ./app/
COPY .env.example .env.example

# Runtime directories
RUN mkdir -p logs uploads

EXPOSE 8000

HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
