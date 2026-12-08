import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
UPSTREAM = ROOT / "TRELLIS"
RUNS = APP / "runs"
DATA = APP / "data"
MODEL = Path(os.environ.get("TRELLIS_MODEL", ROOT / "models/TRELLIS-image-large"))
os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")
os.environ.setdefault("TORCH_HOME", str(ROOT / "torch-cache"))
os.environ.setdefault("U2NET_HOME", str(ROOT / "models/rembg"))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(UPSTREAM))
RUNS.mkdir(exist_ok=True)
