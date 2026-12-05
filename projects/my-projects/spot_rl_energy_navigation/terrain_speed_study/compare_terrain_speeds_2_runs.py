"""Run two traversals of each terrain before moving to the next speed."""

import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    benchmark = Path(__file__).with_name("compare_terrain_speeds.py")
    sys.argv[1:1] = ["--repeats", "2", "--order", "speed-first"]
    runpy.run_path(str(benchmark), run_name="__main__")
