import pathlib
import sys

# Scripts live in the repo root (no package) — same import style the scripts
# themselves use.
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
