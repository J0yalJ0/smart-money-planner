"""Loads the trained models and categorises one transaction line.

Category  = experiment D in results/moneydata_experiments: the average of two
            ensembles, each the mean of a BiLSTM+attention and a TF-IDF baseline:
              - trained on synthetic UK transactions   (models/)
              - trained on real MoneyData transactions (models/moneydata/)
            D scored best of the tested models on the MoneyData test split and
            Surge AI US (see results/metrics.json).
Key words = the two BiLSTMs' attention weights over the cleaned words, averaged.

The BiLSTMs run in NumPy (backend/numpy_bilstm.py) from exported weights, so the
API doesn't need TensorFlow. Output matches Keras.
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

MODEL_SETS = (MODELS_DIR, MODELS_DIR / "moneydata")   # synthetic, MoneyData


class Predictor:
    def __init__(self):
        self.sets = [(NumpyBiLSTM(d / "bilstm_attention.npz"), joblib.load(d / "baseline.joblib"))
                     for d in MODEL_SETS]

    def probabilities(self, text: str):
        """Class probabilities (CATEGORIES order) and attention per word slot,
        for an already-cleaned line."""
        probs, alphas = [], []
        for bilstm, baseline in self.sets:
            p_nn, alpha = bilstm.predict(text)
            probs.append((p_nn + baseline.predict_proba([text])[0]) / 2)
            alphas.append(alpha)
        return np.mean(probs, axis=0), np.mean(alphas, axis=0)

    def predict(self, description: str) -> dict:
        text = clean(description)
        probs, alpha = self.probabilities(text)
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
