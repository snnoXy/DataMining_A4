"""
config.py – Shared constants and settings for Assignment 4.
"""
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_TRAIN    = Path("income.csv")
DATA_TEST     = Path("income_test.csv")
TEMPLATE_FILE = Path("predictions_template.csv")
FIGURES_DIR   = Path("figures")

# ── Feature columns ───────────────────────────────────────────────────────────
NUM_COLS = ["age", "education", "workinghours", "ability to speak english"]
CAT_COLS = ["workclass", "marital status", "occupation", "sex",
            "gave birth this year"]
TARGET   = "income"

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5
