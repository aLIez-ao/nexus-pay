"""Medición de latencia de inferencia (p50/p95) con calentamiento."""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .api import create_app
from .artifacts import load_artifact
from .config import load_config

EXAMPLE = {
    "amount": 1250.50,
    "elapsed_seconds": 42.0,
    "n_tx_24h": 6,
    "avg_amount_30d": 310.0,
    "distance_from_home_km": 820.0,
    "hour_of_day": 3,
    "terminal_type": "online",
    "country": "OTHER",
}


def _stats(times_s: list[float]) -> dict[str, float]:
    ms = np.asarray(times_s) * 1000
    return {
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "mean_ms": float(ms.mean()),
    }


def _time(fn, warmup: int, iterations: int) -> list[float]:
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _example_for_predictor(predictor) -> dict:
    features = predictor.manifest["features"]
    if list(features["columns"]) == list(
        (*features.get("numeric", []), *features.get("categorical", []))
    ) and set(features["columns"]) == set(EXAMPLE):
        return EXAMPLE
    example = {column: 0.0 for column in features["numeric"]}
    example.update({column: "BENCHMARK" for column in features["categorical"]})
    return example


def run_benchmark(artifact_dir: str, warmup: int, iterations: int, batch_sizes: list[int]) -> dict:
    predictor = load_artifact(artifact_dir)
    example = _example_for_predictor(predictor)
    result: dict = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor() or "n/d",
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "warmup": warmup,
        "iterations": iterations,
        "notes": "Sin tiempo de red. 'api_asgi' incluye validación Pydantic y serialización pero no un socket real.",
    }

    # modelo directo, por tamaño de lote (incluye armado del DataFrame y preprocesamiento)
    for b in batch_sizes:
        df = pd.DataFrame([example] * b)
        times = _time(lambda: predictor.predict_proba(df), warmup, max(iterations // max(b // 8, 1), 50))
        result[f"inference_batch_{b}"] = {**_stats(times), "batch_size": b}

    # un POST /predict completo mediante el cliente ASGI (sin red)
    from fastapi.testclient import TestClient

    with TestClient(create_app(artifact_dir)) as client:
        def call():
            r = client.post("/predict", json=example)
            r.raise_for_status()

        result["api_asgi_single_request"] = {**_stats(_time(call, warmup, iterations)), "batch_size": 1}
    return result


def main(argv: list[str] | None = None) -> None:
    """`nexus-benchmark`: escribe reports/latency.json."""
    ap = argparse.ArgumentParser(description="Mide la latencia de inferencia")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--artifact", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    b = cfg["benchmark"]
    res = run_benchmark(
        args.artifact or cfg["paths"]["artifacts_dir"], b["warmup"], b["iterations"], b["batch_sizes"]
    )
    out = Path(cfg["paths"]["reports_dir"]) / "latency.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict) and "p50_ms" in v:
            print(f"{k:<26} p50={v['p50_ms']:.2f} ms  p95={v['p95_ms']:.2f} ms")
    print(f"Escrito {out}")


if __name__ == "__main__":
    main()
