"""Run three 2 m traversals per terrain at each commanded speed."""

import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    benchmark = Path(__file__).with_name("compare_terrain_speeds.py")
    sys.argv[1:1] = ["--distance", "2", "--repeats", "3", "--order", "speed-first"]
    runpy.run_path(str(benchmark), run_name="__main__")
