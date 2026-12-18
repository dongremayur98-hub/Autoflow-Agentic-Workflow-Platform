FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

FROM python:3.12-slim AS runtime
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
# Uid 10001 and a real home: uvx caches the fetch server there.
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml uv.lock alembic.ini main.py mcp_servers.json ./
COPY autoflow ./autoflow
COPY mcp_servers ./mcp_servers
COPY migrations ./migrations
# mcp_servers.json starts servers with `uv run`; without this a non-root uv would try to re-sync the venv.
ENV PATH=/app/.venv/bin:$PATH UV_NO_SYNC=1 PYTHONUNBUFFERED=1
USER app
EXPOSE 8000
CMD ["uvicorn", "autoflow.api:app", "--host", "0.0.0.0", "--port", "8000"]
