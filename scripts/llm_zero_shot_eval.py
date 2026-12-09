"""Zero-shot comparison: a large language model (Groq API, free tier) categorises
the same lines as the trained models, with NO training on any of our data.

Only the public datasets are sent (MoneyData, Surge AI US, Ryan Ward AU) -
never user data, and the live app does not use this.

    setx GROQ_API_KEY "<your key>"        (once; not stored in this repo)
    python scripts/llm_zero_shot_eval.py [--model openai/gpt-oss-120b]

Protocol
- One fixed prompt, written from the category definitions in src/moneydata.py
  (the label mapping), never tuned on any test set.
- Input = the same cleaned text (src/text.py clean) the trained models see.
- 20 lines per request (to stay inside the free token limits), lines from all
  sets shuffled together (seed 42) so a batch never holds one test set alone.
  Answers are forced into the 8 categories by a strict JSON schema;
  temperature 0, seed 42 (Groq: determinism best effort).
- Scored on MoneyData validation (reference) and test (unseen merchants),
  Surge AI US, Ryan Ward AU, and the 511 time-split 2022 rows.
- Caveat recorded with the results: the public datasets may have been in the
  language model's pre-training data.
Answers are cached in results/accuracy_experiments/llm_cache_<model>.json, so a
rerun only asks for missing lines. Writes the "llm_zero_shot_<model>" section of
results/accuracy_experiments.json.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from config import CATEGORIES, SEED  # noqa: E402
from exp_common import ROOT, record  # noqa: E402
from moneydata import distinct_lines, load_raw, map_rows, split_by_merchant  # noqa: E402
from train_moneydata import score, test_sets  # noqa: E402

URL = "https://api.groq.com/openai/v1/chat/completions"
BATCH = 20
TPM_BUDGET = 7000          # stay under the free tier's 8K tokens per minute

SYSTEM = """You categorise UK bank transaction descriptions into exactly one of 8 categories.
The text is lowercased, punctuation is removed and every number is replaced by 0.
Descriptions are often cut off after about 18 characters.

Categories:
- Groceries: supermarkets and food shops (e.g. tesco, lidl, sainsburys, a local grocer).
- Eating out: restaurants, cafes, coffee shops, pubs, bars, takeaways and food delivery.
- Transport: trains, buses, taxis, ride hailing, flights, fuel, parking, car costs, travel tickets.
- Subscriptions: recurring digital services: streaming, music, audiobooks, apps, software, cloud.
- Bills: energy, water, phone, broadband, tv licence, insurance, rent, mortgage, bank fees, council tax.
- Shopping: retail purchases: online marketplaces (amazon), clothes, electronics, home and diy, gifts.
- Health: pharmacies, doctors, dentists, opticians, therapy, gyms and fitness.
- Income: money received: salary, wages, interest, travel reimbursements, transfers in from people.

You get numbered transactions. Categorise each one on its own; the transactions are unrelated.
Return one answer per id, with the single best category."""


def api_key():
    k = os.environ.get("GROQ_API_KEY")
    if not k and sys.platform == "win32":          # set with setx after this shell started
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
                k = winreg.QueryValueEx(h, "GROQ_API_KEY")[0]
        except OSError:
            k = None
    if not k:
        sys.exit("GROQ_API_KEY is not set. Run:  setx GROQ_API_KEY \"<your key>\"")
    return k


def schema(n):
    return {"type": "object", "additionalProperties": False, "required": ["answers"],
            "properties": {"answers": {
                "type": "array", "minItems": n, "maxItems": n,
                "items": {"type": "object", "additionalProperties": False,
                          "required": ["id", "category"],
                          "properties": {"id": {"type": "integer"},
                                         "category": {"type": "string", "enum": CATEGORIES}}}}}}


def ask(key, model, texts):
    """Returns ({text: category or None}, tokens used)."""
    user = "\n".join(f"{i}. {t}" for i, t in enumerate(texts, 1))
    body = {"model": model, "temperature": 0, "seed": SEED,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "categories", "strict": True, "schema": schema(len(texts))}}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "User-Agent": "smart-money-planner-eval"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.load(r)
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                wait = float(e.headers.get("retry-after") or 20 * (attempt + 1))
                print(f"    HTTP {e.code}, waiting {wait:.0f}s", flush=True)
                time.sleep(wait)
                continue
            sys.exit(f"Groq API error {e.code}: {e.read().decode()[:500]}")
    else:
        sys.exit("Groq API: too many retries")
    used = out.get("usage", {}).get("total_tokens", 0)
    got = {t: None for t in texts}
    try:
        for a in json.loads(out["choices"][0]["message"]["content"])["answers"]:
            i = int(a["id"])
            if 1 <= i <= len(texts) and a["category"] in CATEGORIES:
                got[texts[i - 1]] = a["category"]
    except (ValueError, KeyError, TypeError):
        pass
    return got, used


def time_split_rows():
    d = load_raw()
    d["date"] = pd.to_datetime(d["Transaction Date"], format="%d/%m/%Y")
    d["label"] = map_rows(d)
    t = d.dropna(subset=["label"])
    t = t[t.date >= pd.Timestamp("2022-01-01")]
    return t.text.tolist(), t.label.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    model = ap.parse_args().model
    key = api_key()

    lines = distinct_lines(load_raw())
    lines["split"] = split_by_merchant(lines, seed=SEED)
    sets = {s: (lines[lines.split == s].text.tolist(), lines[lines.split == s].label.tolist())
            for s in ("val", "test")}
    evals = {"moneydata_val (reference)": sets["val"], "moneydata_test": sets["test"]}
    evals.update(test_sets())
    evals["time_split_2022_rows"] = time_split_rows()

    cache_file = (ROOT / "results" / "accuracy_experiments" /
                  f"llm_cache_{model.replace('/', '_').replace(':', '_')}.json")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = sorted({t for x, _ in evals.values() for t in x} - {t for t, c in cache.items() if c})
    random.Random(SEED).shuffle(todo)
    print(f"{len(todo)} distinct lines to ask ({len(cache)} cached), {BATCH} per request")

    t0, window, total_tokens = time.time(), [], 0
    for b in range(0, len(todo), BATCH):
        now = time.time()
        window = [(ts, n) for ts, n in window if now - ts < 60]
        if sum(n for _, n in window) > TPM_BUDGET:               # pace to the token limit
            time.sleep(60 - (now - window[0][0]) + 1)
        got, used = ask(key, model, todo[b:b + BATCH])
        cache.update(got)
        window.append((time.time(), used))
        total_tokens += used
        cache_file.write_text(json.dumps(cache, indent=1))
        print(f"  {min(b + BATCH, len(todo))}/{len(todo)}  tokens {total_tokens}", flush=True)

    results = {}
    for k, (x, y) in evals.items():
        pred = [cache.get(t) or "None" for t in x]
        s = score(y, pred)
        s["no_valid_answer"] = sum(not cache.get(t) for t in x)
        results[k] = s
        print(f"{k:28s} n {s['n']:4d}  acc {s['accuracy']:.4f}  F1 {s['macro_f1']:.4f}  "
              f"invalid {s['no_valid_answer']}")
    record(f"llm_zero_shot_{model}", {
        "model": f"{model} via the Groq API (free tier), {time.strftime('%Y-%m-%d')}",
        "protocol": "zero-shot, one fixed prompt (in scripts/llm_zero_shot_eval.py) written "
                    "from the category definitions, never tuned on a test set; "
                    f"{BATCH} shuffled lines per request; strict JSON schema with the 8 "
                    f"categories; temperature 0, seed {SEED} (best-effort determinism); "
                    "cleaned text input; only public datasets sent",
        "caveat": "the public datasets (MoneyData, Surge AI, Ryan Ward) may have been part of "
                  "the language model's pre-training data, which could inflate its scores",
        "tokens_this_run": total_tokens,
        "results": results,
    })


if __name__ == "__main__":
    main()
