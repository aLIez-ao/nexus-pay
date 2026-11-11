"""Calibración de Platt: se ajusta únicamente con datos de validación."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Ajusta una regresión logística sobre el logit del puntaje del modelo.

    Con ponderación de clases los puntajes crudos sobrestiman el riesgo; este paso los
    acerca a frecuencias observadas. Es una transformación monótona: no cambia PR-AUC ni ROC-AUC.
    """

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    def _logit(self, p) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), self.eps, 1 - self.eps)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, p, y) -> "PlattCalibrator":
        self.lr.fit(self._logit(p), np.asarray(y).astype(int))
        return self

    def predict(self, p) -> np.ndarray:
        return self.lr.predict_proba(self._logit(p))[:, 1]
