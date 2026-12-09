"""Shared helpers for the accuracy experiments (scripts/time_split_eval.py,
scripts/accuracy_experiments.py).

- record(): merges one section into results/accuracy_experiments.json
- tfidf(): the TF-IDF + LogReg pipeline, with the settings as arguments
- fit_bilstm(): BiLSTM + attention with exactly the architecture and training
  settings of src/train_moneydata.py (its build_bilstm, vocab, word_dropout)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline, make_union  # noqa: E402

from config import CATEGORIES, MAX_CHARS, MAX_WORDS, SEED  # noqa: E402
from text import clean_v2  # noqa: E402

RESULTS = ROOT / "results" / "accuracy_experiments.json"

# The TF-IDF settings used by every earlier baseline (synthetic A and MoneyData B).
TFIDF_DEFAULT = {"word_ngrams": [1, 2], "char_ngrams": [2, 5], "char_analyzer": "char_wb",
                 "char_min_df": 2, "C": 5.0, "class_weight": None}


def record(section: str, data) -> None:
    """Write one section of results/accuracy_experiments.json (other sections kept)."""
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    allr = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    allr[section] = data
    RESULTS.write_text(json.dumps(allr, indent=2))


def tfidf(word_ngrams=(1, 2), char_ngrams=(2, 5), char_analyzer="char_wb", char_min_df=2,
          C=5.0, class_weight=None, preprocessor=None, max_iter=2000):
    return make_pipeline(
        make_union(TfidfVectorizer(ngram_range=tuple(word_ngrams), sublinear_tf=True,
                                   preprocessor=preprocessor),
                   TfidfVectorizer(analyzer=char_analyzer, ngram_range=tuple(char_ngrams),
                                   min_df=char_min_df, sublinear_tf=True,
                                   preprocessor=preprocessor)),
        LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter))


def yid(y):
    return [CATEGORIES.index(c) for c in y]


def fit_tfidf(x, y, sample_weight=None, **params):
    """Fit with integer labels so predict_proba columns follow CATEGORIES."""
    m = tfidf(**params)
    m.fit(x, yid(y), logisticregression__sample_weight=sample_weight)
    assert list(m.classes_) == list(range(len(CATEGORIES)))
    return m


def fit_bilstm(xtr, ytr, xval, yval, export_path=None, fixed_epochs=None):
    """Train BiLSTM + attention exactly as src/train_moneydata.py does.
    Returns (prob_fn, info). Seeded (42) and deterministic ops.
    fixed_epochs: train for exactly this many epochs, no early stopping and no
    validation data (for refitting on train + val with an epoch count that was
    chosen on validation earlier)."""
    import keras
    import spacy
    import tensorflow as tf
    from train_moneydata import (BATCH, LR, MAX_EPOCHS, PATIENCE, build_bilstm, export_npz,
                                 ids, vocab, word_dropout)
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    nlp = spacy.load("en_core_web_md")
    word_vocab, char_vocab = vocab(xtr, str.split), vocab(xtr, list)
    wm = np.zeros((len(word_vocab), nlp.vocab.vectors.shape[1]), np.float32)
    for i, w in enumerate(word_vocab[2:], start=2):
        if nlp.vocab.has_vector(w):
            wm[i] = nlp.vocab.get_vector(w)

    def enc(x):
        return [ids(x, word_vocab, str.split, MAX_WORDS), ids(x, char_vocab, list, MAX_CHARS)]

    model = build_bilstm(wm, len(char_vocab))
    xaug, yaug = word_dropout(xtr, ytr, np.random.default_rng(SEED))
    if fixed_epochs:
        model.fit(enc(xaug), np.array(yid(yaug)), batch_size=BATCH, shuffle=True,
                  epochs=fixed_epochs, verbose=0)
        epochs = {"fixed_epochs": fixed_epochs}
    else:
        hist = model.fit(enc(xaug), np.array(yid(yaug)), batch_size=BATCH, shuffle=True,
                         epochs=MAX_EPOCHS, verbose=0,
                         validation_data=(enc(xval), np.array(yid(yval))),
                         callbacks=[keras.callbacks.EarlyStopping(
                             monitor="val_accuracy", mode="max", patience=PATIENCE,
                             restore_best_weights=True)])
        epochs = {"best_epoch": int(np.argmax(hist.history["val_accuracy"])) + 1,
                  "epochs_run": len(hist.history["val_accuracy"])}
    info = {"train_lines": len(xtr), "train_lines_after_augmentation": len(xaug),
            "word_vocab": len(word_vocab), "params": int(model.count_params()), **epochs,
            "settings": "as src/train_moneydata.py (spaCy en_core_web_md frozen, BiLSTM 64, "
                        "attention 64, char CNN 128x4, dense 128, Adam 5e-4, batch 64, "
                        "<=20 epochs, early stopping val_accuracy patience 4, word dropout, "
                        "seed 42)"}
    if export_path is not None:
        from numpy_bilstm import NumpyBiLSTM
        export_npz(model, word_vocab, char_vocab, export_path)
        nn = NumpyBiLSTM(export_path)
        chk = list(dict.fromkeys(list(xval) + list(xtr[:300])))
        pk, pn = model.predict(enc(chk), verbose=0), np.stack([nn.predict(t)[0] for t in chk])
        info["numpy_export_check"] = {"lines": len(chk),
                                      "same_category": int((pk.argmax(1) == pn.argmax(1)).sum())}
        assert info["numpy_export_check"]["same_category"] == len(chk)
        return (lambda x: np.stack([nn.predict(t)[0] for t in x])), info
    return (lambda x: model.predict(enc(list(x)), verbose=0)), info


class Lexicon:
    """Category distribution per word, counted on training lines only.
    A line's lexicon probabilities = mean over its known words (uniform if none)."""

    def __init__(self, x, y, min_count=3):
        counts = {}
        for t, c in zip(x, y):
            for w in set(clean_v2(t).split()):
                counts.setdefault(w, np.zeros(len(CATEGORIES)))[CATEGORIES.index(c)] += 1
        self.p = {w: (v + 0.1) / (v.sum() + 0.1 * len(CATEGORIES))
                  for w, v in counts.items() if v.sum() >= min_count}
        self.min_count = min_count

    def predict_proba(self, x):
        out = []
        for t in x:
            known = [self.p[w] for w in clean_v2(t).split() if w in self.p]
            out.append(np.mean(known, 0) if known else np.full(len(CATEGORIES), 1 / len(CATEGORIES)))
        return np.array(out)
