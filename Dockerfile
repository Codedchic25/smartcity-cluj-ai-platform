# ============================================================================
# STAGE 1 — Builder (Caching dependențe + Instalare proiect din uv.lock)
# ============================================================================
FROM python:3.12-slim-bookworm AS builder

# Copiem binarul oficial uv direct din imaginea oficială Astral (mult mai rapid decât pip install uv)
COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /workspace

# Etapa 1: Instalăm DOAR librăriile din uv.lock (pentru Docker Layer Cache)
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project

# Etapa 2: Copiem codul sursă al aplicației
COPY . /workspace

# Etapa 3: Sincronizăm proiectul peste librăriile deja aflate în cache
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

# ============================================================================
# STAGE 2 — Production Layer (Mediu curat, ușor și sigur)
# ============================================================================
FROM python:3.12-slim-bookworm

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/workspace/.venv/bin:$PATH" \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Copiem din Builder doar mediul virtual izolat (.venv) și codul aplicației
COPY --from=builder /workspace/.venv /workspace/.venv
COPY . /workspace/

EXPOSE 8501

HEALTHCHECK --interval=30s \
    --timeout=10s \
    --start-period=30s \
    --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Pornim direct din .venv (datorită PATH="/workspace/.venv/bin:$PATH")
CMD ["sh", "-c", "python seed_db.py && streamlit run main.py"]
