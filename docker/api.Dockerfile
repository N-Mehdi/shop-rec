# API and bootstrap image: shoprec package with the "serving" extra (CPU-only torch).
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && apt-get clean

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_NO_CACHE=1 \
    UV_HTTP_TIMEOUT=300 \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra serving --no-install-project

COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY results ./results
RUN uv sync --frozen --no-dev --extra serving

EXPOSE 8000
CMD ["uvicorn", "shoprec.serving.api:build_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
