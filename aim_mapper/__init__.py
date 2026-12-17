"""Generate osu! aim maps from a song."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
