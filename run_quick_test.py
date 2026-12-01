"""Press Run on this file for a 15-30 min smoke test (output in _quick_test/, NOT for the paper)."""
import subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.exit(subprocess.run([sys.executable, str(here / "run_all.py"), "--quick"]).returncode)
