"""Project configuration values."""

from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20
CROSS_VALIDATION_FOLDS = 3
CALIBRATION_FOLDS = 3

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "report"

DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip"
DATA_ZIP_PATH = DATA_DIR / "bank_marketing.zip"
PREFERRED_DATA_FILES = (
    "bank-additional-full.csv",
    "bank-full.csv",
    "bank.csv",
)

TARGET_COLUMN = "y"
LEAKAGE_COLUMNS = ("duration",)

COST_PER_CONTACT = 5.0
VALUE_PER_CONVERSION = 100.0

PERMUTATION_REPEATS = 5
PERMUTATION_MAX_ROWS = 3000

THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.01


def ensure_project_directories() -> None:
    """Create folders needed by the project."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
