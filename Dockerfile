FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# scikit-learn and PyTorch use OpenMP at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Dependencies first: editing the code does not reinstall them. CPU-only PyTorch avoids several GB of CUDA.
COPY requirements.lock ./
RUN python -m pip install "$(grep '^torch==' requirements.lock)" --index-url https://download.pytorch.org/whl/cpu \
    && grep -v '^pytest==' requirements.lock > /tmp/requirements.txt \
    && python -m pip install -r /tmp/requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN python -m pip install --no-deps . \
    && useradd --create-home --uid 1000 nexus \
    && mkdir -p artifacts reports data history \
    && chown nexus artifacts reports history

USER nexus

ENV NEXUSPAY_ARTIFACT_DIR=/app/artifacts/latest
EXPOSE 8000

CMD ["uvicorn", "fraud_detection.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
