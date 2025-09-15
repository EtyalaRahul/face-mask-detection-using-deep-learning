# config.py
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "dataset"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", os.path.join(BASE_DIR, "outputs"))
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")
HIST_DIR = os.path.join(OUTPUT_DIR, "histories")
RESULTS_JSON = os.path.join(OUTPUT_DIR, "results_summary.json")

IMG_SIZE = 64
BATCH_SIZE = 32
NUM_WORKERS = 0
NUM_EPOCHS = 12

# device determined at runtime in scripts; keep a default fallback
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

OPTIMIZERS = {
    "SGD": {"type": "SGD", "lr": 1e-2, "momentum": 0.9},
    "Adam": {"type": "Adam", "lr": 1e-3},
    "RMSprop": {"type": "RMSprop", "lr": 1e-3},
    "Adagrad": {"type": "Adagrad", "lr": 1e-2},
}

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(HIST_DIR, exist_ok=True)
