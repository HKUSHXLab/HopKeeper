#!/usr/bin/env python3
"""CLI: count (and optionally list) agg_hop features for any RelBench task / hop."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hopkeeper.count import count_agg_hop, plan_agg_hop
from hopkeeper.planner import DEFAULT_AGGS
from hopkeeper.schema import schema_bundle_from_relbench


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="rel-f1")
    ap.add_argument("--task", default="driver-top3")
    ap.add_argument("--hop", type=int, nargs="+", required=True, help="One or more H values")
    ap.add_argument(
        "--mode",
        choices=("multipath", "unique_hop_table", "bfs_table"),
        default="multipath",
    )
    ap.add_argument(
        "--aggs",
        default=",".join(DEFAULT_AGGS),
        help="Comma-separated aggregators",
    )
    ap.add_argument("--list", action="store_true", help="Print every feature name")
    ap.add_argument("--json", action="store_true", help="Machine-readable summaries")
    args = ap.parse_args()

    aggs = tuple(a.strip() for a in args.aggs.split(",") if a.strip())

    # preload once
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    ds = get_dataset(args.dataset, download=False)
    task = get_task(args.dataset, args.task, download=False)
    db = ds.get_db()
    train = task.get_table("train")
    bundle = schema_bundle_from_relbench(db, task, train)

    summaries = []
    for H in args.hop:
        summary = count_agg_hop(bundle, H, mode=args.mode, aggregators=aggs)
        summaries.append(summary)

        if args.json:
            continue

        print(f"=== {args.dataset}/{args.task}  H={H}  mode={args.mode}  n={summary.total} ===")
        print("aggregators:", ",".join(aggs))
        print("by_hop:", dict(sorted(summary.by_hop.items())))
        print("by_end_table:", dict(sorted(summary.by_end_table.items())))
        if args.list:
            specs = plan_agg_hop(bundle, H, mode=args.mode, aggregators=aggs)
            assert len(specs) == summary.total, (len(specs), summary.total)
            cur = None
            for s in specs:
                if s.hops != cur:
                    cur = s.hops
                    print(f"\n-- hop {cur} --")
                path = " → ".join(s.path)
                if s.agg == "passthrough":
                    print(f"  passthrough {s.end_table}.{s.column}")
                elif s.column is None:
                    print(f"  {s.agg}({s.end_table}) via {path}")
                else:
                    print(f"  {s.agg}({s.end_table}.{s.column}) via {path}")
        print()

    if args.json:
        print(json.dumps([s.to_dict() for s in summaries], indent=2))


if __name__ == "__main__":
    main()
