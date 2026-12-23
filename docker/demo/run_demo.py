"""Starts experiment.py on one processor core (same options), or another file with --script.

Open3D's Poisson solver starts one busy thread per core that it sees when it is loaded, and
hangs under a CPU quota (docker --cpus). Tying the process to a core first avoids that. With
two cores Open3D crashed once in our runs; SEEBELOW_CPUS sets the number.
"""
import os
import runpy
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    if hasattr(os, "sched_setaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        wanted = int(os.environ.get("SEEBELOW_CPUS", "1"))
        start = int(time.time())
        os.sched_setaffinity(0, {cores[(start + i) % len(cores)] for i in range(wanted)})
    name = "experiment.py"
    if "--script" in sys.argv:
        at = sys.argv.index("--script")
        name = sys.argv[at + 1]
        del sys.argv[at:at + 2]
    runpy.run_path(str(Path(__file__).with_name(name)), run_name="__main__")
