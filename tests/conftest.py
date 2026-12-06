import sys
from pathlib import Path

# Permet "from src import ..." quand pytest est lancé depuis la racine du projet
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
