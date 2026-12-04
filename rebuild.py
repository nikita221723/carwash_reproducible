"""Rebuild baseline processed data and map from the frozen snapshot, offline."""
import subprocess
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for script in ('prepare_dataset.py','make_map.py'):
    subprocess.run([sys.executable,str(ROOT/script)],cwd=ROOT,check=True)
if not (ROOT/'data/processed/prices_template.csv').exists():
    subprocess.run([sys.executable,str(ROOT/'make_price_template.py')],cwd=ROOT,check=True)
