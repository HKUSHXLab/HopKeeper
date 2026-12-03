#!/usr/bin/env python3
"""Plan + execute order-invariant agg_hop features via fastdfs dfs2sql."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _build_rdb(dataset: str):
    from fastdfs.api import create_rdb
    from fastdfs.transform import (
        CanonicalizeTypes,
        FeaturizeDatetime,
        FillMissingPrimaryKey,
        FilterColumn,
        HandleDummyTable,
        RDBTransformPipeline,
        RDBTransformWrapper,
    )
    from relbench.datasets import get_dataset

    ds = get_dataset(dataset, download=False)
    db = ds.get_db()
    tables = {n: t.df.copy() for n, t in db.table_dict.items()}
    pkeys = {n: t.pkey_col for n, t in db.table_dict.items() if t.pkey_col}
    fkeys = []
    for n, t in db.table_dict.items():
        for fk, pk_t in (t.fkey_col_to_pkey_table or {}).items():
            fkeys.append((n, fk, pk_t, db.table_dict[pk_t].pkey_col))
    time_cols = {
        n: t.time_col
        for n, t in db.table_dict.items()
        if getattr(t, "time_col", None)
    }
    rdb = create_rdb(
        tables,
        name=dataset,
        primary_keys=pkeys,
        foreign_keys=fkeys,
        time_columns=time_cols,
    )
    steps = [
        HandleDummyTable(),
        FillMissingPrimaryKey(),
        RDBTransformWrapper(FeaturizeDatetime(features=["epochtime"])),
        RDBTransformWrapper(FilterColumn(drop_dtypes=["text"])),
        RDBTransformWrapper(CanonicalizeTypes()),
    ]
    return RDBTransformPipeline(steps)(rdb), db


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="rel-f1")
    p.add_argument("--task", default="driver-top3")
    p.add_argument("--hop", type=int, default=2)
    p.add_argument("--max-nest", type=int, default=2)
    p.add_argument("--split", default="train")
    p.add_argument("--limit-rows", type=int, default=0, help="0 = all rows")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()

    from relbench.tasks import get_task

    from hopkeeper.directed_plan import summarize_plan
    from hopkeeper.session import AggHopSession

    rdb, db = _build_rdb(args.dataset)
    task = get_task(args.dataset, args.task, download=False)
    table = task.get_table(args.split)
    target = table.df[[task.entity_col, task.time_col]].copy()
    if args.limit_rows and args.limit_rows > 0:
        target = target.head(args.limit_rows).reset_index(drop=True)
    pk = db.table_dict[task.entity_table].pkey_col
    key_mappings = {task.entity_col: f"{task.entity_table}.{pk}"}

    with AggHopSession(
        rdb,
        key_mappings,
        entity_table=task.entity_table,
        agg_hop=args.hop,
        max_nest=args.max_nest,
        cutoff_time_column=task.time_col,
    ) as sess:
        if args.plan_only:
            # force plan via a tiny compute then exit before caring about values
            mat = sess.compute(target.head(min(5, len(target))).reset_index(drop=True))
            summary = summarize_plan(sess.planned or [])
            print(json.dumps({k: summary[k] for k in ("total", "by_nest", "by_hop")}, indent=2))
            for n in summary["names"][:30]:
                print(n)
            if len(summary["names"]) > 30:
                print(f"... ({len(summary['names'])} total)")
            return

        mat = sess.compute(target)
        summary = summarize_plan(sess.planned or [])
        print(
            f"=== {args.dataset}/{args.task} H={args.hop} nest≤{args.max_nest} "
            f"n_plan={summary['total']} matrix={mat.shape} ==="
        )
        print("by_nest:", summary["by_nest"])
        print("by_hop:", summary["by_hop"])

        out = args.out_dir
        if out is None:
            out = (
                ROOT
                / "runs"
                / f"{args.dataset}_{args.task}_h{args.hop}_n{args.max_nest}"
            )
        out.mkdir(parents=True, exist_ok=True)
        names_path = out / "feature_names.txt"
        names_path.write_text("\n".join(summary["names"]) + "\n")
        mat_path = out / f"{args.split}_features.parquet"
        mat.to_parquet(mat_path, index=False)
        meta = {
            "dataset": args.dataset,
            "task": args.task,
            "hop": args.hop,
            "max_nest": args.max_nest,
            "split": args.split,
            "n_features_planned": summary["total"],
            "matrix_shape": list(mat.shape),
            "by_nest": summary["by_nest"],
            "by_hop": summary["by_hop"],
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"wrote {names_path}")
        print(f"wrote {mat_path}")


if __name__ == "__main__":
    main()
