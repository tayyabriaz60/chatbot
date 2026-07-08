FROM python:3.13.5-slim

WORKDIR /app

# Install CPU-only torch FIRST, from PyTorch's dedicated CPU wheel index. Without
# this, pip's default resolver pulls the CUDA build of torch (2.5+ GB of unusable
# NVIDIA/cuDNN/Triton packages on Render's CPU-only instances), which is almost
# certainly why earlier deploys never finished starting up in time.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch

# Install the rest of the app's dependencies (sentence-transformers' torch
# requirement is already satisfied by the CPU wheel installed above).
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
