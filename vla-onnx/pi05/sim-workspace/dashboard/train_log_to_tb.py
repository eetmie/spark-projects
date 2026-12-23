"""Turn the training logs into TensorBoard runs. Only reads the logs, so it cannot disturb a training.

    python train_log_to_tb.py LOG_DIR OUT_DIR [--follow SECONDS]

Every LOG_DIR/train-EXP.log becomes the run EXP; a log with several starts gives EXP, EXP-2, ...
OUT_DIR must be empty: all points are written again at every start.
"""

import argparse
import datetime as dt
import pathlib
import re
import time

from tensorboardX import SummaryWriter

START = "Running on: "  # train.py's first log line
DATE = re.compile(r"INFO:(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d)")
PROGRESS = re.compile(r"^(\d\d:\d\d:\d\d)\.\d+ .*Progress on: ([\d.]+)(k?)it/\S+ rate:([\d.]+)(s/it|it/s)")
STEP = re.compile(r"Step (\d+): (.+)")
VALUE = re.compile(r"(\w+)=([-+\w.]+)")
HELDOUT = re.compile(r"HELDOUT step (\d+): ([\d.]+|nan|inf)")
MEMORY = re.compile(r"memguard: (\d+) GB available, lowest")


def attempts(text: str) -> list[list[str]]:
    """The finished lines of each training start in the log."""
    parts = [[]]
    for line in re.split(r"[\r\n]+", text[: text.rfind("\n") + 1]):
        if START in line and any(START in earlier for earlier in parts[-1]):
            parts.append([])
        parts[-1].append(line)
    return parts


def parse(lines: list[str]) -> tuple[list[tuple[str, int, float]], list[tuple[int, float]]]:
    """(tag, step, value) rows, and the (step, unix time) pairs of the progress lines."""
    rows, clock, day, last, step = [], [], None, "", 0
    for line in lines:
        if m := DATE.search(line):
            day, last = dt.date.fromisoformat(m[1]), m[2]
        if m := PROGRESS.search(line):
            if day and m[1] < last:  # progress lines carry no date: count the midnights
                day += dt.timedelta(days=1)
            last, step = m[1], round(float(m[2]) * (1000 if m[3] else 1))
            if day:
                clock.append((step, dt.datetime.combine(day, dt.time.fromisoformat(m[1])).timestamp()))
            if rate := float(m[4]):
                rows.append(("speed/seconds_per_step", step, rate if m[5] == "s/it" else 1 / rate))
        elif m := STEP.search(line):
            rows += [(f"train/{key}", int(m[1]), float(value)) for key, value in VALUE.findall(m[2])]
        elif m := HELDOUT.search(line):
            rows.append(("heldout/loss", int(m[1]), float(m[2])))
        elif m := MEMORY.search(line):
            rows.append(("machine/available_gb", step, float(m[1])))
    return rows, clock


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("logs", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--follow", type=float, default=0, help="keep reading, this many seconds apart")
    a = p.parse_args()
    writers, seen, sizes = {}, {}, {}
    while True:
        for log in sorted(a.logs.glob("train-*.log")):
            if sizes.get(log) == (size := log.stat().st_size):
                continue
            sizes[log] = size
            for k, lines in enumerate(attempts(log.read_text(errors="replace")), 1):
                name = log.stem.removeprefix("train-") + (f"-{k}" if k > 1 else "")
                rows, clock = parse(lines)
                for tag, step, value in rows:
                    if step in seen.setdefault((name, tag), set()):
                        continue
                    seen[name, tag].add(step)
                    if name not in writers:
                        writers[name] = SummaryWriter(str(a.out / name))
                    when = next((t for s, t in clock if s >= step), clock[-1][1] if clock else log.stat().st_mtime)
                    writers[name].add_scalar(tag, value, step, walltime=when)
        for writer in writers.values():
            writer.flush()
        if not a.follow:
            break
        time.sleep(a.follow)
    for (name, tag), steps in sorted(seen.items()):
        print(f"{name} {tag}: {len(steps)} points, last step {max(steps)}")


if __name__ == "__main__":
    main()
