#!/usr/bin/env python3
"""Smoke: plan agg_hop features for rel-f1/driver-top3."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from relbench.datasets import get_dataset
from relbench.tasks import get_task

from hopkeeper.planner import plan_agg_hop_features


def main() -> None:
    ds = get_dataset("rel-f1", download=False)
    task = get_task("rel-f1", "driver-top3", download=False)
    db = ds.get_db()
    train = task.get_table("train")

    for H in (1, 2, 3):
        for multipath in (False, True):
            specs = plan_agg_hop_features(
                db, task, train, agg_hop=H, multipath=multipath
            )
            by_end = Counter(s.end_table for s in specs)
            print(
                f"H={H} multipath={multipath}: n={len(specs)} "
                f"by_end={dict(sorted(by_end.items()))}"
            )
        print()


if __name__ == "__main__":
    main()
