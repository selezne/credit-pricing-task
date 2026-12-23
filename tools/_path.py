import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "participant_files", ROOT / "tools"):
    sys.path.insert(0, str(p))
