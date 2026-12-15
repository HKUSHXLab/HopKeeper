"""Plan names are stable, and cutoff time is passed into SQL."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from fastdfs.api import create_rdb
from fastdfs.dfs.base_engine import DFSConfig
from fastdfs.dfs.dfs2sql_engine import DFS2SQLEngine

from hopkeeper.execute import plan_features_for_rdb
from hopkeeper.session import AggHopSession
from tests.test_execute_dfs2sql import _synth_rdb_and_target


def test_plan_names_do_not_depend_on_hash_seed():
    """Same plan names under PYTHONHASHSEED=0 and 1."""
    script = r"""
import sys
from pathlib import Path
ROOT = Path(%r)
sys.path.insert(0, str(ROOT))
from tests.test_directed_planner import make_bundle
from hopkeeper.directed_plan import plan_names
print('\n'.join(plan_names(make_bundle(), agg_hop=2, max_nest=2)))
""" % str(ROOT)
    outs = []
    for seed in ("0", "1"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        p = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        outs.append(p.stdout.strip().splitlines())
    assert outs[0] == outs[1], (outs[0][:5], outs[1][:5])


def _sql_texts_for_cutoff(*, include_cutoff_time: bool, use_cutoff: bool):
    rdb, target = _synth_rdb_and_target()
    # add a time column on orders for cutoff predicates to attach
    orders = rdb.get_table("orders").copy()
    orders["t"] = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    from fastdfs.api import create_rdb

    users = rdb.get_table("users")
    products = rdb.get_table("products")
    rdb = create_rdb(
        {"users": users, "products": products, "orders": orders},
        primary_keys={"users": "uid", "products": "pid", "orders": "oid"},
        foreign_keys=[
            ("orders", "uid", "users", "uid"),
            ("orders", "pid", "products", "pid"),
        ],
        time_columns={"orders": "t"},
    )
    target = target.copy()
    target["date"] = pd.to_datetime(target["date"])
    config = DFSConfig(
        engine="dfs2sql",
        use_cutoff_time=use_cutoff,
        include_cutoff_time=include_cutoff_time,
        max_depth=2,
        dfs2sql_merge_queries=False,
    )
    _b, _p, feats, _hops = plan_features_for_rdb(
        rdb,
        target,
        {"uid": "users.uid"},
        entity_table="users",
        agg_hop=2,
        max_nest=1,
    )
    # keep one agg feature for readable SQL
    feats = [f for f in feats if "MAX(orders[uid].qty)" in f.get_name()]
    assert feats, "expected MAX(orders[uid].qty) feature"
    engine = DFS2SQLEngine(config)
    tdf = target.copy()
    tdf.insert(0, "__target_index__", range(len(tdf)))
    builder, path = engine.open_builder(config)
    try:
        engine.ingest_rdb_tables(builder, rdb, feats)
        engine.ingest_or_replace_target(
            builder, tdf, "__target_index__", "date" if use_cutoff else None, ["uid"]
        )
        sqls, _order, _c = engine.plan_feature_sqls(
            builder, feats, "date" if use_cutoff else None, config
        )
        return [s.sql() if hasattr(s, "sql") else str(s) for s in sqls]
    finally:
        from fastdfs.dfs.dfs2sql_engine import release_duckdb

        release_duckdb(builder.db, path if config.engine_path is None else None)


def test_cutoff_column_is_passed_into_sql():
    with_cut = _sql_texts_for_cutoff(include_cutoff_time=False, use_cutoff=True)
    no_cut = _sql_texts_for_cutoff(include_cutoff_time=False, use_cutoff=False)
    assert with_cut, "expected SQL with cutoff"
    joined = "\n".join(with_cut).lower()
    assert "cutoff" in joined or "__time_for_cutoff__" in joined or "<" in joined
    # without cutoff, should not reference cutoff helper table name
    no_joined = "\n".join(no_cut).lower()
    assert "__cutoff_time__" not in no_joined


def test_include_cutoff_time_changes_the_comparison():
    strict = "\n".join(
        _sql_texts_for_cutoff(include_cutoff_time=False, use_cutoff=True)
    )
    inclusive = "\n".join(
        _sql_texts_for_cutoff(include_cutoff_time=True, use_cutoff=True)
    )
    # FeatureBlockWithCutoffTime uses LT vs LTE
    assert "<" in strict
    # inclusive should contain <= somewhere in time predicate
    assert "<=" in inclusive.replace("<=>", "")  # crude; LTE renders as <=
    # and they should differ
    assert strict != inclusive


def test_agg_hop_session_plans_once():
    rdb, target = _synth_rdb_and_target()
    with AggHopSession(
        rdb,
        {"uid": "users.uid"},
        entity_table="users",
        agg_hop=2,
        max_nest=2,
        cutoff_time_column=None,
    ) as sess:
        m1 = sess.compute(target)
        assert sess._n_plan_calls == 1
        m2 = sess.compute(target.iloc[:1].reset_index(drop=True))
        assert sess._n_plan_calls == 1
        assert sess._n_target_ingest_calls >= 2
        f1 = [c for c in m1.columns if c not in ("uid", "date")]
        f2 = [c for c in m2.columns if c not in ("uid", "date")]
        assert f1 == f2
        assert len(m2) == 1
        assert sess.n_features_ == len(f1)
