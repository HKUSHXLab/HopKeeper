"""RelBench entry point for HopKeeper."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .planner import DEFAULT_AGGS
from .session import AggHopSession

logger = logging.getLogger(__name__)

# Same history-table name RelArena uses, so past-label feature names line up.
TARGET_HISTORY_TABLE_NAME = "_RDBL_target_history"

# Process-level cache: (id(db), history_id, table.df id, max_hop, max_nest, aggs)
# -> (matrix, hop_map)
_MATRIX_CACHE: dict[tuple[Any, ...], tuple[pd.DataFrame, dict[str, int]]] = {}
# (id(db), history_id) -> transformed RDB (with history table when enabled)
_RDB_CACHE: dict[tuple[Any, ...], Any] = {}


def _history_cache_id(task, history_table) -> Any:
    """Stable cache token for the history label frame (or None)."""
    if history_table is None or not getattr(task, "time_col", None):
        return None
    df = getattr(history_table, "df", None)
    return None if df is None else id(df)


def _history_frame(task, history_table) -> pd.DataFrame:
    """``(entity, time, target)`` frame injected as the label-history table."""
    from fastdfs.utils.type_utils import safe_convert_to_string

    cols = [task.entity_col, task.time_col, task.target_col]
    df = history_table.df[cols].copy()
    df[task.entity_col] = safe_convert_to_string(df[task.entity_col])
    return df


def _add_history_table(rdb, task, history_df: pd.DataFrame):
    """Add history with FK → entity and ``time_column`` for leak-free cutoff."""
    entity_pk = rdb.get_table_metadata(task.entity_table).primary_key
    rdb = rdb.add_table(
        dataframe=history_df,
        name=TARGET_HISTORY_TABLE_NAME,
        time_column=task.time_col,
        foreign_keys=[(task.entity_col, task.entity_table, entity_pk)],
    )
    rdb = rdb.canonicalize_key_types()
    rdb.validate_key_consistency()
    return rdb


def _build_rdb_from_relbench_db(db, *, task=None, history_table=None) -> Any:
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

    tables = {}
    for n, t in db.table_dict.items():
        df = t.df.copy()
        # RelBench dumps sometimes leave pandas index columns; fastdfs rejects them.
        drop = [c for c in df.columns if str(c).startswith("Unnamed")]
        if drop:
            df = df.drop(columns=drop)
        tables[n] = df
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
        name=getattr(getattr(db, "metadata", None), "name", "relbench"),
        primary_keys=pkeys,
        foreign_keys=fkeys,
        time_columns=time_cols,
    )
    # Inject past labels *before* transforms so FeaturizeDatetime hits history time.
    if (
        history_table is not None
        and task is not None
        and getattr(task, "time_col", None)
    ):
        rdb = _add_history_table(rdb, task, _history_frame(task, history_table))
    steps = [
        HandleDummyTable(),
        FillMissingPrimaryKey(),
        RDBTransformWrapper(FeaturizeDatetime(features=["epochtime"])),
        RDBTransformWrapper(FilterColumn(drop_dtypes=["text"])),
        RDBTransformWrapper(CanonicalizeTypes()),
    ]
    return RDBTransformPipeline(steps)(rdb)


def _rdb_for_db(db, *, task=None, history_table=None) -> Any:
    hist_id = _history_cache_id(task, history_table)
    key = (id(db), hist_id)
    if key not in _RDB_CACHE:
        # Drop stale entries when the RelArena phase DB object changes.
        if _RDB_CACHE and next(iter(_RDB_CACHE))[0] != id(db):
            _RDB_CACHE.clear()
        _RDB_CACHE[key] = _build_rdb_from_relbench_db(
            db, task=task, history_table=history_table
        )
    return _RDB_CACHE[key]


def _temporal_diff(df: pd.DataFrame, time_col: str | None) -> pd.DataFrame:
    """Match RelArena ``_temporal_diff`` for ``*_epochtime`` columns."""
    epochtime_cols = [c for c in df.columns if "_epochtime" in c]
    if not epochtime_cols:
        return df
    df = df.copy()
    drop = [c for c in epochtime_cols if "std" in c.lower()]
    df = df.drop(columns=drop, errors="ignore")
    keep = [c for c in epochtime_cols if c not in drop]
    if not keep or time_col is None or time_col not in df.columns:
        return df
    cutoff_ns = df[time_col].astype("datetime64[ns]").astype("int64").astype("float64")
    for col in keep:
        sanitized = col.replace("(", "_").replace(")", "").replace(".", "_")
        while "__" in sanitized:
            sanitized = sanitized.replace("__", "_")
        df[f"{sanitized.strip('_')}_diff"] = cutoff_ns - df[col].astype("float64")
        df = df.drop(columns=[col])
    return df


def _calendar_features(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    ts = pd.to_datetime(df[time_col])
    df = df.copy()
    for name, values in [
        ("year", ts.dt.year),
        ("month", ts.dt.month),
        ("day", ts.dt.day),
        ("dayofweek", ts.dt.dayofweek),
    ]:
        df[f"{time_col}.{name}"] = values.astype("float64")
    return df


def _strip_depth_prefix(col: str) -> str:
    # d12__NAME → NAME
    if col.startswith("d") and "__" in col:
        head, rest = col.split("__", 1)
        if head[1:].isdigit():
            return rest
    return col


def compute_collector_features(
    task,
    db,
    table,
    *,
    depth: int,
    max_hop: int = 4,
    max_nest: int = 2,
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
    keep_anchor_columns: bool = True,
    history_table=None,
    periodic: bool = False,
    periods: tuple[str, ...] = ("week", "month", "quarter", "year"),
) -> pd.DataFrame:
    """
    HopKeeper features for one label table, sliced to ``hops <= depth``.

    When ``history_table`` is set and ``task.time_col`` exists, injects
    ``_RDBL_target_history`` (same contract as RelArena DFS) so past-label
    aggregates are planned under cutoff. Computes once at ``max_hop`` per
    (db, history, table.df) and reuses for shallower depths.

    When ``periodic`` is true and ``task.time_col`` exists, every timed-child
    ``Agg`` site also emits hierarchical ``PeriodAgg`` features (inner then
    outer over period buckets; default outer==inner).
    """
    if depth < 0:
        raise ValueError(depth)
    hop_budget = max(depth, max_hop)
    # Without a cutoff column the history join can't be made leak-free.
    if history_table is not None and not getattr(task, "time_col", None):
        history_table = None
    if periodic and not getattr(task, "time_col", None):
        periodic = False

    hist_id = _history_cache_id(task, history_table)
    period_key = (True, tuple(periods)) if periodic else (False, ())
    cache_key = (
        id(db),
        hist_id,
        id(table.df),
        hop_budget,
        max_nest,
        aggregators,
        period_key,
    )
    if cache_key not in _MATRIX_CACHE:
        rdb = _rdb_for_db(db, task=task, history_table=history_table)
        entity_table = task.entity_table
        pk = db.table_dict[entity_table].pkey_col
        key_mappings = {task.entity_col: f"{entity_table}.{pk}"}
        # label frame without target (passthrough target would leak)
        anchors = table.df.drop(columns=[task.target_col], errors="ignore").copy()
        if task.entity_col in anchors.columns:
            anchors[task.entity_col] = anchors[task.entity_col].astype("string")

        with AggHopSession(
            rdb,
            key_mappings,
            entity_table=entity_table,
            agg_hop=hop_budget,
            max_nest=max_nest,
            aggregators=aggregators,
            cutoff_time_column=task.time_col,
            periodic=periodic,
            periods=periods,
        ) as sess:
            mat = sess.compute(anchors)
            planned = list(sess.planned or [])
            # Prefer the hop map keyed by feature name and the dN__ column prefix.
            name_to_hop = dict(sess.hop_by_name)
            for p in planned:
                name_to_hop.setdefault(p.name, p.hops)

        # Map output columns to the planned hop, not a library depth counter.
        hop_map: dict[str, int] = {}
        n_unmatched = 0
        for c in mat.columns:
            base = _strip_depth_prefix(c)
            if c in name_to_hop:
                hop_map[c] = name_to_hop[c]
            elif base in name_to_hop:
                hop_map[c] = name_to_hop[base]
            elif c in (task.entity_col, task.time_col):
                hop_map[c] = 0
            else:
                hop_map[c] = 0
                n_unmatched += 1
        if n_unmatched:
            logger.warning(
                "%s matrix columns did not match a planned hop; counted as hop 0",
                n_unmatched,
            )

        n_hist = sum(1 for p in planned if TARGET_HISTORY_TABLE_NAME in p.name)
        from .periodic import unwrap_period_root

        n_period = sum(1 for p in planned if unwrap_period_root(p.expr) is not None)

        # Align row order/index with label table
        mat = mat.set_axis(table.df.index)
        _MATRIX_CACHE[cache_key] = (mat, hop_map)
        logger.info(
            "planned=%s matrix=%s max_hop=%s nest<=%s history=%s history_feats=%s period_feats=%s",
            len(planned),
            mat.shape,
            hop_budget,
            max_nest,
            "on" if hist_id is not None else "off",
            n_hist,
            n_period,
        )

    matrix, hop_map = _MATRIX_CACHE[cache_key]
    keep = [c for c in matrix.columns if hop_map.get(c, 0) <= depth]
    sliced = matrix.loc[:, keep].copy()

    # Ensure anchors present for RelArena temporal/calendar / FeaturePipeline
    if task.entity_col in table.df.columns and task.entity_col not in sliced.columns:
        sliced[task.entity_col] = table.df[task.entity_col].to_numpy()
    if task.time_col and task.time_col in table.df.columns and task.time_col not in sliced.columns:
        sliced[task.time_col] = table.df[task.time_col].to_numpy()

    sliced = _temporal_diff(sliced, task.time_col)
    drop = {task.target_col}
    if keep_anchor_columns:
        if task.time_col and task.time_col in sliced.columns:
            sliced = _calendar_features(sliced, task.time_col)
    else:
        drop.add(task.entity_col)
        if task.time_col:
            drop.add(task.time_col)
    # Match RelArena ``build_dfs_features``: FeaturizeDatetime keeps raw datetime
    # columns (retain_original=True), so the post-DFS matrix still has
    # datetime64 / object dtypes. ``type_columns`` converts datetime → float ns
    # and splits categoricals — without this TabPFN hits
    # ``Cannot cast DatetimeArray/object to float64``.
    from relarena_core.featurization.columns import type_columns

    feats, _cats = type_columns(sliced, drop)
    logger.info(
        "slice hop<=%s: cols=%s rows=%s categoricals=%s",
        depth,
        feats.shape[1],
        len(feats),
        len(_cats),
    )
    return feats


compute_features = compute_collector_features
