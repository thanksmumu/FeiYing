"""Recompute the historical comparison from per-scene elapsed times and audited scores."""
import csv
from pathlib import Path
from statistics import mean, stdev
import math


def main():
    records = {}
    with Path(__file__).with_name("chrome23.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["arm"], int(row["repeat"]), row["task"]
            elapsed = float(row["wall_s"])
            passed, total = int(row["checks_passed"]), int(row["checks_total"])
            if key in records or not (0 <= passed <= total and total > 0 and math.isfinite(elapsed) and elapsed > 0):
                raise ValueError(key)
            records[key] = (elapsed, passed, total)
    tasks = {task: total for (_, _, task), (_, _, total) in records.items()}
    if len(tasks) != 7 or sum(tasks.values()) != 23 or len(records) != 84:
        raise ValueError("Expected 4 configurations x 3 trials x 7 tasks")
    print("Arm   Suite (s)     Step    vs A   Checks    Tasks")
    for arm in "ABCD":
        times = []
        score = successes = 0
        for rep in (1, 2, 3):
            elapsed = 0
            for task, total in tasks.items():
                seconds, passed, possible = records[arm, rep, task]
                if possible != total:
                    raise ValueError("Inconsistent denominator for " + task)
                elapsed += seconds
                score += passed
                successes += passed == total
            times.append(elapsed)
        current = mean(times)
        if arm == "A":
            base = previous = current
        print(f"{arm:3} {current:6.2f} ± {stdev(times):4.2f}   {previous/current:.2f}x   "
              f"{base/current:.2f}x   {score:2}/69     {successes:2}/21")
        previous = current


if __name__ == "__main__":
    main()
