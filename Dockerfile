# ─── Build stage ──────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ─── Runtime stage ────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Runtime system dependencies (Pillow / OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project source
COPY . .

ENV PYTHONPATH=/app

# Expose serve port (informational; actual binding is set in docker-compose /
# docker run -p flag)
EXPOSE 8000

# Default: run with local source and standard config.
# Override via docker run args, e.g.:
#   docker run <image> training.epochs=10 data_ingestion.source=local
# Note: entrypoint.sh is already copied above by "COPY . ."
RUN chmod +x entrypoint.sh
ENTRYPOINT ["./entrypoint.sh"]
