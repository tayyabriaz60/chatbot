FROM python:3.13.5-slim

WORKDIR /app

# Install dependencies first so this layer is cached unless requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project, including the pre-built Chroma index so we
# don't need to re-scrape or re-embed at deploy time.
# scraper/ is intentionally excluded — it's a local-only tool (see requirements-scraper.txt)
# and isn't needed by the running chat API.
COPY chat/ ./chat/
COPY embeddings/ ./embeddings/
COPY data/ ./data/
COPY widget/ ./widget/

# Render assigns the listen port dynamically via $PORT — do not hardcode it.
CMD ["sh", "-c", "uvicorn chat.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
