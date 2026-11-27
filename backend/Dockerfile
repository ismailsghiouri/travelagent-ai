# --- Build stage: install the app and its dependencies into an isolated virtualenv ---
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build
# Dependencies first, so the layer is reused while only the code changes. Installing the
# project with an empty `app` package pulls them in without copying the sources yet.
COPY pyproject.toml ./
RUN mkdir app && touch app/__init__.py && pip install . && pip uninstall -y travelagent-backend
COPY app ./app
RUN pip install --no-deps .

# --- Runtime stage: only the virtualenv and the files needed at startup, non-root ---
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --system app && useradd --system --gid app --no-create-home app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY alembic.ini ./
COPY migrations ./migrations

USER app
EXPOSE 8000
# Bring the schema up to date, sync the read-only role used by query_database, then serve.
CMD ["sh", "-c", "alembic upgrade head && python -m app.db.readonly_role && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
