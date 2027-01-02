FROM node:22-bookworm-slim AS node
FROM node AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci --no-fund --no-audit --registry=https://registry.npmjs.org --replace-registry-host=always
COPY frontend/ ./
RUN npm run build

FROM nginx:1.28-alpine AS web
COPY deploy/nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=ui /ui/dist /usr/share/nginx/html

FROM python:3.12-slim-bookworm AS app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_PYTHON_PREFERENCE=only-system \
    UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" \
    TIKTOKEN_CACHE_DIR=/app/.videomind/models/tiktoken
WORKDIR /app
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=ui /ui/node_modules/quickjs-wasi /app/frontend/node_modules/quickjs-wasi
COPY frontend/runtime.mjs /app/frontend/runtime.mjs
RUN pip install --no-cache-dir uv==0.12.7
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY agent/src/ ./agent/src/
COPY database/ ./database/
# Rebuild the local wheel when COPY changes even if the package version is unchanged.
RUN uv sync --no-cache --locked --no-dev --no-editable \
    && useradd --create-home --uid 10001 app \
    && mkdir -p .videomind && chown app:app .videomind
COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY worker.py ./
COPY deploy/entry.py ./entry.py
USER app
ENTRYPOINT ["python", "entry.py"]
CMD ["api"]
