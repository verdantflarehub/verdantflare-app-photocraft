FROM python:3.11-slim-bookworm

ARG PHOTOCRAFT_VERSION=0.24.1
ARG PHOTOCRAFT_LINUX_SHA256=4fb3c548c8c1590252e174730659258c03ba31f1272a33ff146685d373720d4f

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libgl1 libegl1 libgles2 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install locked PhotoCraft v0.24.1 Linux x86_64 release and verify SHA-256
RUN set -eux; \
    url="https://github.com/storytold/photocraft/releases/download/v${PHOTOCRAFT_VERSION}/photocraft-${PHOTOCRAFT_VERSION}-linux-x86_64.tar.gz"; \
    curl -fsSL "$url" -o /tmp/photocraft.tar.gz; \
    echo "${PHOTOCRAFT_LINUX_SHA256}  /tmp/photocraft.tar.gz" | sha256sum -c -; \
    mkdir -p /opt/photocraft; \
    tar -xzf /tmp/photocraft.tar.gz -C /opt/photocraft; \
    rm -f /tmp/photocraft.tar.gz; \
    find /opt/photocraft -maxdepth 4 -ls; \
    cli_bin="$(find /opt/photocraft -type f -name 'photocraft-cli' | head -n 1)"; \
    if [ -z "$cli_bin" ]; then cli_bin="$(find /opt/photocraft -type f -name 'photocraft' | head -n 1)"; fi; \
    test -n "$cli_bin"; \
    chmod 755 "$cli_bin"; \
    ln -sf "$cli_bin" /usr/local/bin/photocraft-cli; \
    /usr/local/bin/photocraft-cli --version

WORKDIR /app
COPY pyproject.toml VERSION ./
COPY photocraft_app ./photocraft_app
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

ENV PHOTOCRAFT_CLI_PATH=/usr/local/bin/photocraft-cli \
    PHOTOCRAFT_SANDBOX_ROOT=/tmp/photocraft-sandbox \
    PHOTOCRAFT_MODELS_ROOT=/models \
    PHOTOCRAFT_ASSETS_ROOT=/assets \
    PHOTOCRAFT_DB_PATH=/data/photocraft/operations.db \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/matplotlib

EXPOSE 8444
CMD ["python", "-m", "photocraft_app.entrypoint"]
