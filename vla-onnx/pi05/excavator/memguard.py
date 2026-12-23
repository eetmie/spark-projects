"""Run a command and end it if the machine runs out of memory (GPU and CPU share it on the DGX Spark).

    python excavator/memguard.py [--floor-gb 8] -- COMMAND...

Without this the kernel's OOM killer picks a victim, which can be someone else's program. Watches Linux's
MemAvailable; stops only the command's own process group (SIGTERM, 20 s later SIGKILL) and exits with 99.
"""

import argparse
import os
import signal
import subprocess
import sys
import time


def available_gb() -> float:
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1e6


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--floor-gb", type=float, default=8)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    child = subprocess.Popen(a.command[a.command[:1] == ["--"] :], start_new_session=True)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda signum, _: os.killpg(child.pid, signum))
    lowest, reported = available_gb(), time.time()
    while child.poll() is None:
        time.sleep(0.5)
        free = available_gb()
        lowest = min(lowest, free)
        if free < a.floor_gb:
            print(f"memguard: {free:.1f} GB available is below {a.floor_gb} GB, stopping", flush=True)
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
            return 99
        if time.time() - reported > 600:
            print(f"memguard: {free:.0f} GB available, lowest so far {lowest:.0f} GB", flush=True)
            reported = time.time()
    print(f"memguard: command ended with {child.returncode}, lowest available {lowest:.0f} GB", flush=True)
    return child.returncode


if __name__ == "__main__":
    sys.exit(main())
