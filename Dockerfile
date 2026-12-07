# Smart Money Planner - live app (Render free web service, Docker)
# Stage 1 builds the React app; stage 2 runs FastAPI, which serves both the
# API (/api/*) and the built app (/) from one link.

# ---------- 1. Build the frontend ----------
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---------- 2. Python API + models (no TensorFlow) ----------
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY --chown=user backend/ backend/
COPY --chown=user src/ src/
COPY --chown=user models/ models/
COPY --chown=user results/ results/
COPY --from=web --chown=user /web/dist frontend/dist

# Writable folders: per-visitor budgets and category corrections
RUN mkdir -p data backend/states && chown -R user:user /app
USER user

# Render sets PORT (default 10000); 7860 is used when running elsewhere.
EXPOSE 10000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
