"""Loads the trained models and categorises one transaction line.

Category  = average of BiLSTM+attention and TF-IDF baseline probabilities
            (the ensemble scored best in results/metrics.json).
Key words = the BiLSTM attention weights over the cleaned words.

The BiLSTM runs in NumPy (backend/numpy_bilstm.py) from weights exported by
src/export_numpy.py, so the API doesn't need TensorFlow. Output matches Keras.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from config import CATEGORIES, MAX_WORDS, MODELS_DIR  # noqa: E402
from numpy_bilstm import NumpyBiLSTM  # noqa: E402
from text import clean  # noqa: E402


class Predictor:
    def __init__(self):
        self.bilstm = NumpyBiLSTM(MODELS_DIR / "bilstm_attention.npz")
        self.baseline = joblib.load(MODELS_DIR / "baseline.joblib")

    def predict(self, description: str) -> dict:
        text = clean(description)
        probs_nn, alpha = self.bilstm.predict(text)
        probs_base = self.baseline.predict_proba([text])
        probs = (probs_nn + probs_base[0]) / 2
        order = np.argsort(-probs)
        words = text.split()[:MAX_WORDS]
        weights = alpha[: len(words)]
        if len(weights) and weights.sum() > 0:
            weights = weights / weights.sum()
        tokens = [{"word": w, "weight": round(float(a), 3)} for w, a in zip(words, weights)]
        keywords = [t["word"] for t in sorted(tokens, key=lambda t: -t["weight"])
                    if len(t["word"]) > 1][:3]
        return {
            "description": description,
            "cleaned": text,
            "category": CATEGORIES[int(order[0])],
            "confidence": round(float(probs[order[0]]), 3),
            "top": [{"category": CATEGORIES[int(i)], "prob": round(float(probs[i]), 3)}
                    for i in order[:3]],
            "tokens": tokens,
            "keywords": keywords,
        }
