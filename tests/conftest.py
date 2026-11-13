import os

os.environ["JUDGEBIAS_NO_SYNC"] = "1"   # tests never read or write the repo's results/ folder
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
