# SPDX-License-Identifier: Apache-2.0
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app/control_plane/src \
    NKI_BOX_STACK_CONFIG=/app/configs/stacks/canonical_10_4_2.yaml \
    PORT=8080

WORKDIR /app

RUN groupadd --gid 10001 nkibox \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin nkibox

COPY pyproject.toml LICENSE NOTICE /app/
COPY src/nki_box/__init__.py /app/src/nki_box/__init__.py
COPY src/nki_box/contracts /app/src/nki_box/contracts
COPY control_plane/src /app/control_plane/src
COPY configs/stacks /app/configs/stacks
COPY configs/hardware /app/configs/hardware

RUN pip install --no-cache-dir \
    "pydantic>=2.7.0,<3.0.0" \
    "pyyaml>=6.0.1" \
    "fastapi>=0.115.0" \
    "uvicorn>=0.30.6" \
    "httpx>=0.27.2" \
    "boto3>=1.35.0"

USER nkibox

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"

CMD ["uvicorn", "core.router:create_app_from_env", "--factory", "--host", "0.0.0.0", "--port", "8080"]
