"""Use only the pinned local implementation, not a platform edition on PYTHONPATH."""
from pathlib import Path
BASE = Path(__file__).resolve().parents[2] / "third_party/EgoQC-Merge-0912"
__path__ = [str(BASE / "egoqc")]
