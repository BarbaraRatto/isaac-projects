#!/usr/bin/env python3
"""See docs/COMANDI_PC_REALE.md before connecting to a real robot."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent/'src'))
from spot_real.runner import main

if __name__ == '__main__':
    raise SystemExit(main())
