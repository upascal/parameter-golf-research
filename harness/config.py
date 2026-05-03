"""Path constants and configuration for the experimentation harness."""
from pathlib import Path

HARNESS_DIR = Path(__file__).parent
PROJECT_DIR = HARNESS_DIR.parent
TRAIN_SCRIPT = PROJECT_DIR / "train_gpt.py"
LAUNCH_SCRIPT = PROJECT_DIR / "launch.py"
DB_PATH = HARNESS_DIR / "experiments.db"
VARIANTS_DIR = HARNESS_DIR / "variants"
EXPERIMENTS_JSONL = PROJECT_DIR / "experiments.jsonl"
LOGS_DIR = PROJECT_DIR / "logs"
