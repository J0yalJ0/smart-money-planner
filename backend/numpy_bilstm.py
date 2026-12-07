"""The trained BiLSTM + attention network, run in plain NumPy.

Same maths and weights as models/bilstm_attention.keras (exported by
src/export_numpy.py), but without TensorFlow, so the API fits in the 512 MB
of free hosting. Dropout layers do nothing at prediction time, so they are left out.
"""
import numpy as np

from config import MAX_CHARS, MAX_WORDS


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _lstm(x, kernel, recurrent, bias):
    """Keras LSTM (gates i, f, c, o) over the real words only; returns all outputs."""
    units = recurrent.shape[0]
    h = np.zeros(units, np.float32)
    c = np.zeros(units, np.float32)
    xw = x @ kernel + bias
    out = np.zeros((len(x), units), np.float32)
    for t in range(len(x)):
        z = xw[t] + h @ recurrent
        i, f, g, o = np.split(z, 4)
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        h = _sigmoid(o) * np.tanh(c)
        out[t] = h
    return out


class NumpyBiLSTM:
    def __init__(self, path):
        w = np.load(path)
        self.w = {k: w[k] for k in w.files if not k.endswith("vocab")}
        self.word_index = {t: i for i, t in enumerate(w["word_vocab"].tolist())}
        self.char_index = {t: i for i, t in enumerate(w["char_vocab"].tolist())}

    def _ids(self, tokens, index, length):
        ids = [index.get(t, 1) for t in tokens[:length]]   # 1 = [UNK], 0 = padding
        return np.array(ids + [0] * (length - len(ids)), np.int64)

    def predict(self, text):
        """Returns (category probabilities, attention weight per word position)."""
        w = self.w
        word_ids = self._ids(text.split(), self.word_index, MAX_WORDS)
        char_ids = self._ids(list(text), self.char_index, MAX_CHARS)

        # Word path: embedding -> BiLSTM over the real words -> attention
        n = int((word_ids != 0).sum())
        units = w["fwd_r"].shape[0]
        h = np.zeros((MAX_WORDS, 2 * units), np.float32)
        if n:
            x = w["word_emb"][word_ids[:n]]
            h[:n, :units] = _lstm(x, w["fwd_k"], w["fwd_r"], w["fwd_b"])
            h[:n, units:] = _lstm(x[::-1], w["bwd_k"], w["bwd_r"], w["bwd_b"])[::-1]
        score = (np.tanh(h @ w["att_W"] + w["att_b"]) @ w["att_v"])[:, 0]
        # As in the trained Keras model, the padding mask stops at the BiLSTM (its
        # outputs are 0 there) and is not passed on to the attention layer, so
        # padding slots keep a small weight. Copied exactly to give the same results.
        alpha = np.exp(score - score.max())
        alpha /= alpha.sum()
        context = alpha @ h

        # Character path: embedding -> Conv1D(kernel 4, 'same', relu) -> global max
        ce = w["char_emb"][char_ids]
        k = w["conv_k"]                                   # (4, 32, 128)
        left = (k.shape[0] - 1) // 2
        padded = np.pad(ce, ((left, k.shape[0] - 1 - left), (0, 0)))
        conv = sum(padded[j:j + MAX_CHARS] @ k[j] for j in range(k.shape[0])) + w["conv_b"]
        char_feats = np.maximum(conv, 0).max(axis=0)

        x = np.concatenate([context, char_feats])
        x = np.maximum(x @ w["d1_k"] + w["d1_b"], 0)
        logits = x @ w["out_k"] + w["out_b"]
        p = np.exp(logits - logits.max())
        return p / p.sum(), alpha
