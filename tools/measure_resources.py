"""Measure wall time and peak RSS for the held-out cold-start matrix."""
import threading
import time

import psutil

from origin.config import default_config
from origin.experiments import load_parser, run_coldstart

cfg = default_config()
parser = load_parser(cfg)
peak = 0
stop = False


def sample() -> None:
    global peak
    proc = psutil.Process()
    while not stop:
        peak = max(peak, proc.memory_info().rss)
        time.sleep(0.02)


t = threading.Thread(target=sample, daemon=True)
t.start()
t0 = time.perf_counter()
run_coldstart(cfg, "artifacts", parser, tag="heldout_coldstart")
seconds = time.perf_counter() - t0
stop = True
t.join(timeout=1)
print(f"COLDSTART_SECONDS={seconds:.2f}")
print(f"PEAK_RSS_MB={peak / (1024 * 1024):.1f}")
