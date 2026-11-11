.PHONY: install data train test benchmark serve

install:
	pip install -r requirements.lock && pip install -e . --no-deps

data:
	nexus-prepare --config configs/default.yaml

train:
	nexus-train --config configs/default.yaml

test:
	pytest -q

benchmark:
	nexus-benchmark --config configs/default.yaml

serve:
	NEXUSPAY_ARTIFACT_DIR=artifacts/latest uvicorn fraud_detection.api:create_app --factory --host 127.0.0.1 --port 8000
