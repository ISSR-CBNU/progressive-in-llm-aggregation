"""Collect finished runs and compare the mean over seeds with the numbers reported in the paper.

Example
    python scripts/summarize.py --root outputs
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs")
    args = ap.parse_args()

    runs = defaultdict(list)          # (dataset, config, variant) -> [best val score]
    meta = {}
    for hist in glob.glob(os.path.join(args.root, "*", "*", "history.json")):
        run_dir = os.path.dirname(hist)
        m = re.match(r"(.+)_(baseline|nq\d+)_seed\d+$", os.path.basename(run_dir))
        if not m:
            continue
        cfg = json.load(open(os.path.join(run_dir, "config.json")))
        metric = cfg["train"]["selection_metric"]
        summary = json.load(open(hist))["summary"]
        key = (cfg["data"]["name"], m.group(1), m.group(2))
        runs[key].append(summary[f"best_val_{metric}"])
        meta[key[:2]] = (metric, cfg.get("paper", {}))

    scale = lambda metric: 100.0 if metric == "UA" else 1.0          # UA is reported in %
    print(f"{'dataset':22s}{'config':16s}{'variant':10s}{'n':>3s}{'mean':>10s}{'std':>9s}{'paper':>10s}")
    for (ds, name, variant), vals in sorted(runs.items()):
        metric, paper = meta[(ds, name)]
        v = np.asarray(vals) * scale(metric)
        ref = paper.get("baseline" if variant == "baseline" else "ours", float("nan"))
        print(f"{ds:22s}{name:16s}{variant:10s}{len(v):3d}{v.mean():10.4f}{v.std():9.4f}{ref:10.4f}")


if __name__ == "__main__":
    main()
