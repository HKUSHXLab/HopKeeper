"""Past-label history is joined under the cutoff."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from fastdfs.api import create_rdb

from hopkeeper.execute import plan_features_for_rdb
from hopkeeper.planner import STANDARD_AGGS
from hopkeeper.relbench import (
    TARGET_HISTORY_TABLE_NAME,
    _MATRIX_CACHE,
    _RDB_CACHE,
    _add_history_table,
    _history_frame,
)
from hopkeeper.session import AggHopSession




def _clear_caches() -> None:
    _MATRIX_CACHE.clear()
    _RDB_CACHE.clear()


def _synth_users_rdb():
    users = pd.DataFrame({"user_id": ["1", "2", "3"], "age": [25.0, 30.0, 35.0]})
    return create_rdb(
        tables={"users": users},
        primary_keys={"users": "user_id"},
    )


def test_history_frame_and_add_table():
    task = SimpleNamespace(
        entity_table="users",
        entity_col="user_id",
        time_col="timestamp",
        target_col="amount",
    )
    history = SimpleNamespace(
        df=pd.DataFrame(
            {
                "user_id": [1, 1, 2],
                "timestamp": pd.to_datetime(
                    ["2020-01-01", "2020-01-02", "2020-01-03"]
                ),
                "amount": [10.0, 20.0, 30.0],
            }
        )
    )
    hf = _history_frame(task, history)
    assert list(hf.columns) == ["user_id", "timestamp", "amount"]
    assert hf["user_id"].dtype == object or str(hf["user_id"].dtype) == "string"

    rdb = _add_history_table(_synth_users_rdb(), task, hf)
    assert TARGET_HISTORY_TABLE_NAME in rdb.table_names
    rels = rdb.get_relationships()
    assert (
        TARGET_HISTORY_TABLE_NAME,
        "user_id",
        "users",
        "user_id",
    ) in rels
    meta = rdb.get_table_metadata(TARGET_HISTORY_TABLE_NAME)
    assert meta.time_column == "timestamp"


def test_plan_includes_history_aggs():
    """Directed plan should emit past-label aggs once history is in the RDB."""
    task = SimpleNamespace(
        entity_table="users",
        entity_col="user_id",
        time_col="timestamp",
        target_col="amount",
    )
    history_df = pd.DataFrame(
        {
            "user_id": ["1", "1", "2", "3"],
            "timestamp": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "amount": [10.0, 20.0, 30.0, 40.0],
        }
    )
    rdb = _add_history_table(_synth_users_rdb(), task, history_df)
    anchors = pd.DataFrame(
        {
            "user_id": ["1", "2", "3"],
            "timestamp": pd.to_datetime(
                ["2020-01-05", "2020-01-05", "2020-01-01"]
            ),
        }
    )
    _bundle, planned, _ft, _hops = plan_features_for_rdb(
        rdb,
        anchors,
        {"user_id": "users.user_id"},
        entity_table="users",
        agg_hop=2,
        max_nest=2,
        aggregators=STANDARD_AGGS,
    )
    hist_names = [p.name for p in planned if TARGET_HISTORY_TABLE_NAME in p.name]
    assert hist_names, f"no history feats in {[p.name for p in planned][:20]}"
    assert any("MEAN" in n and "amount" in n for n in hist_names), hist_names
    assert any("COUNT" in n for n in hist_names), hist_names


def test_history_cutoff_no_leakage():
    """Past-label MEAN must ignore history at/after the anchor cutoff."""
    task = SimpleNamespace(
        entity_table="users",
        entity_col="user_id",
        time_col="timestamp",
        target_col="amount",
    )
    history_df = pd.DataFrame(
        {
            "user_id": ["1", "1", "2", "3"],
            "timestamp": pd.to_datetime(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
            ),
            "amount": [10.0, 20.0, 30.0, 40.0],
        }
    )
    rdb = _add_history_table(_synth_users_rdb(), task, history_df)
    anchors = pd.DataFrame(
        {
            "user_id": ["1", "2", "3"],
            "timestamp": pd.to_datetime(
                ["2020-01-05", "2020-01-05", "2020-01-01"]
            ),
        }
    )
    with AggHopSession(
        rdb,
        {"user_id": "users.user_id"},
        entity_table="users",
        agg_hop=2,
        max_nest=2,
        aggregators=STANDARD_AGGS,
        cutoff_time_column="timestamp",
    ) as sess:
        mat = sess.compute(anchors)
        planned = list(sess.planned or [])

    mean_names = [
        p.name
        for p in planned
        if TARGET_HISTORY_TABLE_NAME in p.name and "MEAN" in p.name and "amount" in p.name
    ]
    assert mean_names, [p.name for p in planned]
    # Prefer the matrix column (may be d{depth}__ prefixed).
    mean_cols = [
        c
        for c in mat.columns
        if TARGET_HISTORY_TABLE_NAME in c and "MEAN" in c and "amount" in c
    ]
    assert mean_cols, list(mat.columns)
    col = mean_cols[0]

    # User 1 @ 2020-01-05: history 10,20 → mean 15
    assert abs(float(mat.iloc[0][col]) - 15.0) < 1e-6, mat.iloc[0][col]
    # User 2 @ 2020-01-05: history 30 → mean 30
    assert abs(float(mat.iloc[1][col]) - 30.0) < 1e-6, mat.iloc[1][col]
    # User 3 @ 2020-01-01: only future history (01-04) → NaN under strict <
    assert pd.isna(mat.iloc[2][col]), mat.iloc[2][col]


@pytest.mark.slow
def test_study_outcome_plans_history_feats():
    """RelBench study-outcome: history table yields past-label plans at H=2."""
    from relbench.base import Table
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    from hopkeeper.relbench import (
        _build_rdb_from_relbench_db,
        compute_collector_features,
    )

    _clear_caches()
    ds = get_dataset("rel-trial", download=False)
    db = ds.get_db(upto_test_timestamp=True)
    task = get_task("rel-trial", "study-outcome", download=False)
    train = task.get_table("train")
    # Tiny anchor slice for speed; history is full train (as in TabPFN-Rel fit).
    anchors = Table(
        df=train.df.iloc[:64].reset_index(drop=True),
        fkey_col_to_pkey_table=train.fkey_col_to_pkey_table,
        pkey_col=train.pkey_col,
        time_col=train.time_col,
    )

    rdb = _build_rdb_from_relbench_db(db, task=task, history_table=train)
    assert TARGET_HISTORY_TABLE_NAME in rdb.table_names

    from hopkeeper.execute import plan_features_for_rdb

    entity_pk = db.table_dict[task.entity_table].pkey_col
    key_mappings = {task.entity_col: f"{task.entity_table}.{entity_pk}"}
    anchor_df = anchors.df.drop(columns=[task.target_col], errors="ignore").copy()
    anchor_df[task.entity_col] = anchor_df[task.entity_col].astype("string")
    _b, planned, _ft, _hops = plan_features_for_rdb(
        rdb,
        anchor_df,
        key_mappings,
        entity_table=task.entity_table,
        agg_hop=2,
        max_nest=2,
        aggregators=STANDARD_AGGS,
    )
    hist = [p.name for p in planned if TARGET_HISTORY_TABLE_NAME in p.name]
    assert hist, "expected past-label features for study-outcome"
    assert any("outcome" in n for n in hist), hist[:20]

    # End-to-end compute path (H=2 on 64 rows) must surface history columns.
    feats = compute_collector_features(
        task,
        db,
        anchors,
        depth=2,
        max_hop=2,
        max_nest=2,
        aggregators=STANDARD_AGGS,
        history_table=train,
    )
    hist_cols = [c for c in feats.columns if TARGET_HISTORY_TABLE_NAME in c]
    assert hist_cols, list(feats.columns)[:30]
    assert len(feats) == 64
