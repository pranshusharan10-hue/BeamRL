FROM ghcr.io/astral-sh/uv:0.12.5 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-emit-project --prune torch --prune stable-baselines3 --prune matplotlib -o /tmp/api.txt && uv pip install --system --no-cache --require-hashes -r /tmp/api.txt
COPY src/beamrl src/beamrl
COPY frontend/public/release frontend/public/release
COPY frontend/public/paired frontend/public/paired
COPY docs/paired/models docs/paired/models
COPY docs/paired/recovery.json docs/paired/recovery.json
USER 10001
EXPOSE 8000
CMD ["uvicorn","beamrl.api.server:app","--host","0.0.0.0","--port","8000","--limit-concurrency","32","--no-access-log"]
