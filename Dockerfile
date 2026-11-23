FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# scikit-learn and PyTorch use OpenMP at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md requirements.lock ./
COPY src ./src
COPY configs ./configs

RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.lock \
    && python -m pip install --no-deps .

ENV NEXUSPAY_ARTIFACT_DIR=/app/artifacts/latest
EXPOSE 8000

CMD ["uvicorn", "fraud_detection.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
