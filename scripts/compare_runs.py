"""Check that two benchmark reports are matched and summarize per-image warm timings."""

import argparse
import json
from pathlib import Path
from statistics import mean


def read(path):
    if path.is_dir():
        path /= "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def compare(old, new):
    if not old or len(old) != len(new):
        raise ValueError("Reports are empty or have different lengths")
    groups = {}
    for a, b in zip(old, new, strict=True):
        for key in ("sha256", "run", "cold", "env"):
            if a[key] != b[key]:
                raise ValueError(f"Different {key} for {a['image']}")

        def settings(item):
            return {k: v for k, v in item["config"].items() if k not in {"out", "repo", "models", "comfy", "images"}}

        if settings(a) != settings(b):
            raise ValueError("Use identical benchmark settings for both runs")
        # Exclude the whole first pass. The first image alone includes cold startup.
        if a["run"] > 0:
            groups.setdefault(a["image"], []).append((a, b))
    if not groups:
        raise ValueError("Use at least two passes to compare warm times")
    for name, pairs in groups.items():
        summary = dict(image=name, runs=len(pairs))
        for label, rows in zip(("baseline", "candidate"), zip(*pairs)):
            summary[label] = {k: mean(row[k] for row in rows) for k in ("shape_s", "paint_s", "export_s", "total_s")}
            peak = max(max(row["shape_peak"] or 0, row["paint_peak"] or 0) for row in rows)
            summary[label]["peak_gib"] = peak / 2**30 if peak else None
            summary[label]["texture"] = rows[0]["texture"]
        if not old[0]["config"]["shape_only"]:
            summary["paint_time_reduction_percent"] = 100 * (
                1 - summary["candidate"]["paint_s"] / summary["baseline"]["paint_s"]
            )
        yield summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    for result in compare(read(args.baseline), read(args.candidate)):
        print(json.dumps(result))
