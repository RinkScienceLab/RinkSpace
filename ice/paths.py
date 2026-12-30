"""Processed data are always local to one job. Generic models may be shared."""
import os
from pathlib import Path
ASSETS=Path(os.environ.get("ICE_ASSET_HOME",".")).resolve()
def asset(path):
    return ASSETS/path
