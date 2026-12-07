"""Retrain on MoneyData and compare with the synthetic-trained models.

Experiments (each scored on the MoneyData test split, Surge AI US and Ryan Ward AU):
  A. the synthetic-trained models in results_synthetic/, as they are
  B. TF-IDF + LogReg and BiLSTM + attention trained on MoneyData only, + ensemble
  C. synthetic + MoneyData combined: skipped, the synthetic training data is not
     in this project (only the models trained on it are, in results_synthetic/).

Macro F1 is averaged over the categories present in each test set's true labels.

Usage (from the project root):
    python src/train_moneydata.py [--out results/moneydata_experiments]
Writes to --out: models/{baseline.joblib,bilstm_attention.keras,bilstm_attention.npz},
metrics.json, splits.csv, split_counts.csv.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.pipeline import make_pipeline, make_union  # noqa: E402

from config import CATEGORIES, MAX_CHARS, MAX_WORDS, SEED  # noqa: E402
from moneydata import SHA256, XLSX, distinct_lines, load_raw, split_by_merchant  # noqa: E402
from numpy_bilstm import NumpyBiLSTM  # noqa: E402
from text import clean  # noqa: E402

DATA = ROOT / "data"
OLD = ROOT / "results_synthetic"
F1_CONVENTION = ("macro F1 = unweighted mean of per-category F1 over the categories "
                 "present in that test set's true labels (sklearn f1_score, "
                 "average='macro', labels=categories in y_true, zero_division=0); "
                 "categories that are only predicted are not averaged in. "
                 "Ryan Ward AU has no Shopping or Health rows, so it averages 6.")

# BiLSTM settings: architecture as the synthetic model (read from its weights,
# 1,067,432 params with a 2,736-word vocab). Training settings as in the
# original project: Adam 5e-4, batch 64, up to 20 epochs, early stopping on
# val accuracy (patience 4, best weights), seed 42; spatial dropout 0.2 after
# the embeddings, dropout 0.4 after concatenation, Dense 128 ReLU, dropout 0.3;
# word-dropout augmentation (one copy per line, one word removed, made once).
UNITS, ATT, CHAR_DIM, FILTERS, KERNEL, DENSE = 64, 64, 32, 128, 4, 128
SPATIAL_DROPOUT, CONCAT_DROPOUT, DENSE_DROPOUT = 0.2, 0.4, 0.3
BATCH, MAX_EPOCHS, PATIENCE, LR = 64, 20, 4, 5e-4


def word_dropout(texts, labels, rng):
    """Before training: add ONE copy of each line with one random word removed.
    One-word lines are not copied."""
    xs, ys = list(texts), list(labels)
    for t, y in zip(texts, labels):
        words = t.split()
        if len(words) > 1:
            drop = int(rng.integers(len(words)))
            xs.append(" ".join(words[:drop] + words[drop + 1:]))
            ys.append(y)
    return xs, ys


# ------------------------------------------------------------------ data
def test_sets():
    maps = json.loads((DATA / "label_mappings.json").read_text())
    sets = {}
    for key, file in (("surge_ai_us", "surgeai_us.csv"), ("ryanward_au", "ryanward_au.csv")):
        spec = maps[key]
        df = pd.read_csv(DATA / file)
        if spec.get("dedupe"):
            df = df.drop_duplicates(spec["dedupe"])
        y = df[spec["label_column"]].map(spec["mapping"])
        df = df[y.notna()]
        sets[key] = (df[spec["text_column"]].map(clean).tolist(), y[y.notna()].tolist())
    return sets


def score(y_true, y_pred):
    labels = [c for c in CATEGORIES if c in set(y_true)]
    per = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(np.mean(per)), 4),
        "categories_averaged": labels,
        "per_category": {c: {"f1": round(float(f), 4), "support": int(y_true.count(c))}
                         for c, f in zip(labels, per)},
    }


# ------------------------------------------------------------------ BiLSTM
def vocab(texts, split):
    counts = {}
    for t in texts:
        for tok in split(t):
            counts[tok] = counts.get(tok, 0) + 1
    return ["", "[UNK]"] + sorted(counts, key=lambda k: (-counts[k], k))


def ids(texts, voc, split, length):
    index = {t: i for i, t in enumerate(voc)}
    out = np.zeros((len(texts), length), np.int64)
    for r, t in enumerate(texts):
        seq = [index.get(tok, 1) for tok in split(t)[:length]]
        out[r, :len(seq)] = seq
    return out


def build_bilstm(word_matrix, n_chars):
    import keras
    from keras import layers

    @keras.saving.register_keras_serializable(package="smp")
    class Attention(layers.Layer):
        """Additive attention over all MAX_WORDS slots. The padding mask is not
        used here (as in the synthetic model, and in backend/numpy_bilstm.py)."""

        def build(self, shape):
            self.W = self.add_weight(name="W", shape=(shape[-1], ATT))
            self.b = self.add_weight(name="b", shape=(ATT,), initializer="zeros")
            self.v = self.add_weight(name="v", shape=(ATT, 1))

        def call(self, h):
            s = keras.ops.tanh(keras.ops.matmul(h, self.W) + self.b)
            a = keras.ops.softmax(keras.ops.squeeze(keras.ops.matmul(s, self.v), -1), axis=-1)
            return keras.ops.sum(h * keras.ops.expand_dims(a, -1), axis=1)

        def compute_mask(self, inputs, mask=None):
            return None

    w_in = keras.Input((MAX_WORDS,), dtype="int64", name="words")
    c_in = keras.Input((MAX_CHARS,), dtype="int64", name="chars")
    x = layers.Embedding(word_matrix.shape[0], word_matrix.shape[1], mask_zero=True,
                         trainable=False, name="word_emb",
                         embeddings_initializer=keras.initializers.Constant(word_matrix))(w_in)
    x = layers.SpatialDropout1D(SPATIAL_DROPOUT, name="word_spatial_dropout")(x)
    h = layers.Bidirectional(layers.LSTM(UNITS, return_sequences=True), name="bilstm")(x)
    ctx = Attention(name="att")(h)
    c = layers.Embedding(n_chars, CHAR_DIM, name="char_emb")(c_in)
    c = layers.SpatialDropout1D(SPATIAL_DROPOUT, name="char_spatial_dropout")(c)
    c = layers.Conv1D(FILTERS, KERNEL, padding="same", activation="relu", name="conv")(c)
    c = layers.GlobalMaxPooling1D()(c)
    z = layers.Concatenate()([ctx, c])
    z = layers.Dropout(CONCAT_DROPOUT)(z)
    z = layers.Dense(DENSE, activation="relu", name="d1")(z)
    z = layers.Dropout(DENSE_DROPOUT)(z)
    out = layers.Dense(len(CATEGORIES), activation="softmax", name="out")(z)
    model = keras.Model([w_in, c_in], out)
    model.compile(keras.optimizers.Adam(LR), "sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def export_npz(model, word_vocab, char_vocab, path):
    g = {l.name: l for l in model.layers}
    fwd, bwd = g["bilstm"].forward_layer, g["bilstm"].backward_layer
    fk, fr, fb = [w.numpy() for w in fwd.weights]
    bk, br, bb = [w.numpy() for w in bwd.weights]
    att = g["att"]
    np.savez(path,
             word_vocab=np.array(word_vocab), char_vocab=np.array(char_vocab),
             word_emb=g["word_emb"].embeddings.numpy(), char_emb=g["char_emb"].embeddings.numpy(),
             fwd_k=fk, fwd_r=fr, fwd_b=fb, bwd_k=bk, bwd_r=br, bwd_b=bb,
             att_W=att.W.numpy(), att_b=att.b.numpy(), att_v=att.v.numpy(),
             conv_k=g["conv"].kernel.numpy(), conv_b=g["conv"].bias.numpy(),
             d1_k=g["d1"].kernel.numpy(), d1_b=g["d1"].bias.numpy(),
             out_k=g["out"].kernel.numpy(), out_b=g["out"].bias.numpy())


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/moneydata_experiments")
    out = ROOT / ap.parse_args().out
    (out / "models").mkdir(parents=True, exist_ok=True)

    sha = hashlib.sha256(XLSX.read_bytes()).hexdigest()
    assert sha == SHA256, f"moneydata.xlsx SHA-256 {sha} != Mendeley listing"

    # --- MoneyData: distinct cleaned lines, merchant-grouped split
    lines = distinct_lines(load_raw())
    lines["split"] = split_by_merchant(lines, seed=SEED)
    assert (lines.groupby("merchant").split.nunique() == 1).all()
    assert set(lines.loc[lines.merchant == "amazon", "split"]) == {"train"}
    lines.to_csv(out / "splits.csv", index=False)
    counts = (lines.groupby(["label", "split"])
              .agg(rows=("rows", "sum"), distinct_lines=("text", "size"),
                   merchants=("merchant", "nunique"))
              .unstack("split", fill_value=0))
    counts.to_csv(out / "split_counts.csv")
    print(counts.to_string())

    part = {s: lines[lines.split == s] for s in ("train", "val", "test")}
    xtr, ytr = part["train"].text.tolist(), part["train"].label.tolist()
    evals = {"moneydata_test": (part["test"].text.tolist(), part["test"].label.tolist())}
    evals.update(test_sets())
    metrics = {
        "_convention": {"macro_f1": F1_CONVENTION,
                        "moneydata": "distinct cleaned lines only (train and evaluation); "
                                     "split by merchant group, Amazon in train only",
                        "surge_ai_us / ryanward_au": "mapped with data/label_mappings.json; "
                                                     "AU deduplicated on description"},
        "data": {"moneydata_sha256": sha,
                 "split_counts": {
                     cat: {s: {k: int(counts.loc[cat, (k, s)])
                               for k in ("rows", "distinct_lines", "merchants")}
                           for s in ("train", "val", "test")}
                     for cat in counts.index},
                 "eval_sizes": {k: len(v[0]) for k, v in evals.items()}},
        "skipped": {"C": "synthetic + MoneyData: the synthetic training data is not in this "
                         "project, only the models trained on it (results_synthetic/)."},
    }

    def run(name, prob_fn):
        res = {}
        for key, (x, y) in evals.items():
            p = prob_fn(x)
            res[key] = score(y, [CATEGORIES[i] for i in p.argmax(1)])
        return res

    # --- A: synthetic-trained models as they are
    old_base = joblib.load(OLD / "models" / "baseline.joblib")
    old_nn = NumpyBiLSTM(OLD / "models" / "bilstm_attention.npz")
    old_nn_p = lambda x: np.stack([old_nn.predict(t)[0] for t in x])  # noqa: E731
    metrics["A_synthetic_models"] = {
        "TF-IDF + LogReg": run("A tfidf", old_base.predict_proba),
        "BiLSTM + attention": run("A bilstm", old_nn_p),
        "Ensemble (BiLSTM + TF-IDF)": run("A ens", lambda x: (old_base.predict_proba(x)
                                                              + old_nn_p(x)) / 2),
    }

    # --- B1: TF-IDF + LogReg on MoneyData train (same settings as before)
    t0 = time.time()
    base = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                   sublinear_tf=True)),
        LogisticRegression(C=5.0, max_iter=2000))
    # integer labels (CATEGORIES index), as the synthetic baseline, so the
    # predict_proba columns follow CATEGORIES order: the server relies on that
    base.fit(xtr, [CATEGORIES.index(c) for c in ytr])
    base_secs = time.time() - t0
    assert list(base.classes_) == list(range(len(CATEGORIES)))
    joblib.dump(base, out / "models" / "baseline.joblib")
    base_p = base.predict_proba

    # --- B2: BiLSTM + attention, frozen spaCy en_core_web_md vectors
    import keras
    import spacy
    import tensorflow as tf
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    nlp = spacy.load("en_core_web_md")
    word_vocab = vocab(xtr, str.split)
    char_vocab = vocab(xtr, list)
    wm = np.zeros((len(word_vocab), nlp.vocab.vectors.shape[1]), np.float32)
    for i, w in enumerate(word_vocab[2:], start=2):
        if nlp.vocab.has_vector(w):
            wm[i] = nlp.vocab.get_vector(w)
    coverage = float((np.abs(wm[2:]).sum(1) > 0).mean())

    def enc(x):
        return [ids(x, word_vocab, str.split, MAX_WORDS), ids(x, char_vocab, list, MAX_CHARS)]

    yid = lambda y: np.array([CATEGORIES.index(c) for c in y])  # noqa: E731
    model = build_bilstm(wm, len(char_vocab))
    # word-dropout augmentation, made once before training (vocab is from the
    # original lines; the copies only remove words, so they add none)
    xaug, yaug = word_dropout(xtr, ytr, np.random.default_rng(SEED))
    print(f"training lines: {len(xtr)} + {len(xaug) - len(xtr)} copies = {len(xaug)}")

    t0 = time.time()
    hist = model.fit(enc(xaug), yid(yaug), batch_size=BATCH, shuffle=True,
                     epochs=MAX_EPOCHS, verbose=2,
                     validation_data=(enc(part["val"].text.tolist()), yid(part["val"].label.tolist())),
                     callbacks=[keras.callbacks.EarlyStopping(
                         monitor="val_accuracy", mode="max", patience=PATIENCE,
                         restore_best_weights=True)])
    nn_secs = time.time() - t0
    best_epoch = int(np.argmax(hist.history["val_accuracy"])) + 1

    model.save(out / "models" / "bilstm_attention.keras")
    export_npz(model, word_vocab, char_vocab, out / "models" / "bilstm_attention.npz")
    np_nn = NumpyBiLSTM(out / "models" / "bilstm_attention.npz")
    np_p = lambda x: np.stack([np_nn.predict(t)[0] for t in x])  # noqa: E731

    # NumPy export must match Keras on every evaluation line
    all_x = sorted({t for x, _ in evals.values() for t in x} | set(part["val"].text))
    pk = model.predict(enc(all_x), verbose=0)
    pn = np_p(all_x)
    check = {"lines": len(all_x), "same_category": int((pk.argmax(1) == pn.argmax(1)).sum()),
             "max_abs_prob_diff": float(np.abs(pk - pn).max())}
    print("NumPy vs Keras:", check)
    assert check["same_category"] == len(all_x), check

    metrics["B_moneydata_only"] = {
        "TF-IDF + LogReg": {"train_seconds": round(base_secs, 1), **run("B tfidf", base_p)},
        "BiLSTM + attention": {
            "train_seconds": round(nn_secs, 1), "epochs": best_epoch,
            "epochs_run": len(hist.history["val_loss"]), "params": int(model.count_params()),
            "word_vocab": len(word_vocab), "spacy_vector_coverage": round(coverage, 4),
            "settings": {"embeddings": "spaCy en_core_web_md 300-d, frozen, padding masked "
                                       "in the BiLSTM", "lstm_units": UNITS,
                         "attention": ATT, "char_dim": CHAR_DIM, "conv": [FILTERS, KERNEL],
                         "dense": DENSE,
                         "dropout": {"spatial_after_word_and_char_embeddings": SPATIAL_DROPOUT,
                                     "after_concatenation": CONCAT_DROPOUT,
                                     "after_dense": DENSE_DROPOUT},
                         "batch": BATCH, "optimizer": f"Adam lr={LR}",
                         "max_epochs": MAX_EPOCHS,
                         "early_stopping": f"val_accuracy, patience {PATIENCE}, best weights",
                         "word_dropout": "before training, one copy of each training line "
                                         "with one random word removed (one-word lines "
                                         "not copied); no per-epoch dropout",
                         "seed": SEED},
            "train_lines": len(xtr), "train_lines_after_augmentation": len(xaug),
            "numpy_export_check": check,
            **run("B bilstm", np_p)},
        "Ensemble (BiLSTM + TF-IDF)": run("B ens", lambda x: (base_p(x) + np_p(x)) / 2),
    }

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # summary table
    rows = []
    for exp in ("A_synthetic_models", "B_moneydata_only"):
        for m, r in metrics[exp].items():
            rows.append({"experiment": exp[0], "model": m,
                         **{k: r[k]["macro_f1"] for k in evals}})
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary_macro_f1.csv", index=False)
    print(table.to_string(index=False))
    print("wrote", out)


if __name__ == "__main__":
    main()
