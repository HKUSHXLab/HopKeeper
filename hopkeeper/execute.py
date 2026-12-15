"""Execute agg_hop plans with FastDFS rf2sql."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

import pandas as pd

from .directed_plan import DEFAULT_PERIODS, plan_directed
from .expr import PlannedFeature
from .lower import entityset_from_frames, lower_planned
from .periodic import unwrap_period_root
from .planner import DEFAULT_AGGS, ColKind
from .schema import SchemaBundle, schema_bundle_from_frames


# Same mapping parse_one_column uses for a FastDFS RDB. A pandas bool or int
# column is stored as float, and free text is not a category.
_RDB_DTYPE_KIND: dict[str, ColKind] = {
    "float": "numeric",
    "category": "categorical",
    "datetime": "datetime",
    "text": "text",
    "timestamp": "numeric",
    "foreign_key": "id",
    "primary_key": "id",
}


def _rdb_dtype_kind(dtype) -> ColKind | None:
    name = getattr(dtype, "value", dtype)
    return _RDB_DTYPE_KIND.get(str(name))


def _kinds_from_rdb(rdb) -> dict[str, dict[str, ColKind]]:
    kinds: dict[str, dict[str, ColKind]] = {}
    for name in rdb.table_names:
        meta = rdb.get_table_metadata(name)
        columns = getattr(meta, "columns", None) or []
        table_kinds: dict[str, ColKind] = {}
        for col in columns:
            kind = _rdb_dtype_kind(getattr(col, "dtype", None))
            if kind is not None:
                table_kinds[col.name] = kind
        kinds[name] = table_kinds
    return kinds


def _rdb_time_cols(rdb) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in rdb.table_names:
        meta = rdb.get_table_metadata(n)
        tcol = getattr(meta, "time_column", None) or getattr(meta, "time_col", None)
        if tcol:
            out[n] = tcol
    return out


def bundle_from_rdb(
    rdb,
    *,
    entity_table: str,
    target_frame: pd.DataFrame,
    key_mappings: dict[str, str],
    target_table: str = "__target__",
    target_id_cols: list[str] | None = None,
) -> SchemaBundle:
    """Build SchemaBundle from a fastdfs RDB + target frame."""
    frames = {n: rdb.get_table(n) for n in rdb.table_names}
    fkeys: dict[str, dict[str, str]] = {n: {} for n in rdb.table_names}
    pkeys: dict[str, str | None] = {}
    for n in rdb.table_names:
        meta = rdb.get_table_metadata(n)
        pkeys[n] = meta.primary_key
        # relationships: (child, child_col, parent, parent_col)
    for child, child_col, parent, _parent_col in rdb.get_relationships():
        fkeys.setdefault(child, {})[child_col] = parent

    id_cols = list(target_id_cols or [])
    id_cols.extend(key_mappings.keys())
    # Engine synthetic index must never be planned/aggregated.
    id_cols.append("__target_index__")
    time_cols = _rdb_time_cols(rdb)
    rdb_kinds = _kinds_from_rdb(rdb)
    bundle = schema_bundle_from_frames(
        frames,
        entity_table=entity_table,
        fkeys=fkeys,
        pkeys=pkeys,
        time_cols=time_cols,
        target_frame=target_frame,
        target_table=target_table,
        target_id_cols=id_cols,
    )
    tables = {}
    for name, table in bundle.tables.items():
        override = rdb_kinds.get(name)
        if not override:
            tables[name] = table
            continue
        columns = dict(table.columns)
        for col, kind in override.items():
            if col in columns:
                columns[col] = kind
        tables[name] = replace(table, columns=columns)
    bundle = replace(bundle, tables=tables)
    # Target FK column is the key_mappings key (may differ from entity pk name).
    if key_mappings:
        tcol = next(iter(key_mappings.keys()))
        if tcol != bundle.entity_pk:
            bundle = replace(bundle, target_entity_fk=tcol)
    return bundle


def _is_period_feature(p: PlannedFeature) -> bool:
    return unwrap_period_root(p.expr) is not None


def plan_features_for_rdb(
    rdb,
    target_dataframe: pd.DataFrame,
    key_mappings: dict[str, str],
    *,
    entity_table: str,
    agg_hop: int,
    max_nest: int = 2,
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
    periodic: bool = False,
    periods: tuple[str, ...] = DEFAULT_PERIODS,
    period_outer_aggs: tuple[str, ...] | None = None,
) -> tuple[SchemaBundle, list[PlannedFeature], list[Any], dict[str, int]]:
    """Plan IR and lower non-period features for FastDFS ``rf2sql``.

    PeriodAgg (and Direct-wrapped PeriodAgg) stay in ``planned`` but are not
    lowered; the session computes them via hierarchical DuckDB SQL.

    Also returns ``hop_by_name``: ``get_name()`` / IR name → IR hop distance.
    """
    bundle = bundle_from_rdb(
        rdb,
        entity_table=entity_table,
        target_frame=target_dataframe,
        key_mappings=key_mappings,
    )
    # Align synthetic target↔entity edge fk name with key_mappings
    # bundle uses entity pk as fk col on target; key_mappings keys are target cols.
    planned = plan_directed(
        bundle,
        agg_hop=agg_hop,
        max_nest=max_nest,
        aggregators=aggregators,
        periodic=periodic,
        periods=periods,
        period_outer_aggs=period_outer_aggs,
    )

    ft_planned = [p for p in planned if not _is_period_feature(p)]
    frames = {n: rdb.get_table(n) for n in rdb.table_names}
    tdf = target_dataframe.copy()
    es = entityset_from_frames(bundle, frames, target_frame=tdf)
    pairs = lower_planned(es, ft_planned)
    ft_feats = [f for _, f in pairs]
    # Hops for materialized columns: key by FT get_name (and IR name).
    hop_by_name = {f.get_name(): p.hops for p, f in pairs}
    for p, f in pairs:
        hop_by_name.setdefault(p.name, p.hops)
    for p in planned:
        if _is_period_feature(p):
            hop_by_name[p.name] = p.hops
            hop_by_name[f"d{p.hops}__{p.name}"] = p.hops
    return bundle, planned, ft_feats, hop_by_name


def compute_agg_hop_matrix(
    rdb,
    target_dataframe: pd.DataFrame,
    key_mappings: dict[str, str],
    *,
    entity_table: str,
    agg_hop: int,
    max_nest: int = 2,
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
    cutoff_time_column: Optional[str] = None,
    config: Any = None,
) -> tuple[pd.DataFrame, list[PlannedFeature]]:
    """Plan at ``agg_hop`` and compute the matrix with FastDFS rf2sql.

    Returns the feature matrix (target columns included) and the plan.
    """
    from fastdfs.dfs.base_engine import DFSConfig, coerce_target_key_types
    from fastdfs.dfs.rf2sql_engine import RF2SQLEngine

    if config is None:
        config = DFSConfig(
            engine="rf2sql",
            use_cutoff_time=bool(cutoff_time_column),
            max_depth=agg_hop,
        )

    target = target_dataframe.copy()
    coerce_target_key_types(rdb, target, key_mappings)
    rdb = rdb.canonicalize_key_types()
    rdb.validate_key_consistency()

    _bundle, planned, ft_feats, _hop_by_name = plan_features_for_rdb(
        rdb,
        target,
        key_mappings,
        entity_table=entity_table,
        agg_hop=agg_hop,
        max_nest=max_nest,
        aggregators=aggregators,
    )

    engine = RF2SQLEngine(config)
    # Mirror DFSEngine.compute_features prep for index column
    original_index = target.index
    target = target.copy()
    target.insert(0, "__target_index__", range(len(target)))
    target_for_engine = target.copy()

    feature_matrix = engine.compute_feature_matrix(
        rdb=rdb,
        target_dataframe=target_for_engine,
        key_mappings=key_mappings,
        cutoff_time_column=cutoff_time_column,
        features=ft_feats,
        config=config,
    )
    # join back like base engine
    merged = target.set_index("__target_index__").join(
        feature_matrix.set_index("__target_index__"), how="left"
    )
    merged.index = original_index
    return merged, planned
