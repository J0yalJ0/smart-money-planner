"""Shared settings for the Smart Money Planner project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42

# The 8 spending categories used everywhere (dataset, model, app).
CATEGORIES = [
    "Groceries",
    "Eating out",
    "Transport",
    "Subscriptions",
    "Bills",
    "Shopping",
    "Health",
    "Income",
]

# Text lengths for the neural models.
MAX_WORDS = 12        # word tokens per transaction line
MAX_CHARS = 64        # characters per transaction line
WORD_VOCAB = 8000
CHAR_VOCAB = 80

for d in (DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
    d.mkdir(parents=True, exist_ok=True)
