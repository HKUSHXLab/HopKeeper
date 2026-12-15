"""Lower a plan to the feature objects in ``ft_types``."""

from __future__ import annotations

import logging
from typing import Any, Iterable

import pandas as pd

from .expr import Agg, Col, Direct, FeatExpr, PeriodAgg, PlannedFeature
from .ft_types import (
    AggregationFeature,
    Count,
    DirectFeature,
    EntitySet,
    IdentityFeature,
    Max,
    Mean,
    Min,
    Mode,
    All,
    Any,
    NumTrue,
    NumUnique,
    PercentTrue,
    RelationshipPath,
    Std,
    Sum,
)
from .schema import SchemaBundle

logger = logging.getLogger(__name__)

_PRIMS = {
    "max": Max,
    "min": Min,
    "mean": Mean,
    "sum": Sum,
    "std": Std,
    "mode": Mode,
    "num_unique": NumUnique,
    "all": All,
    "any": Any,
    "num_true": NumTrue,
    "percent_true": PercentTrue,
    "count": Count,
}


def _col_name(col) -> str:
    return col.name if hasattr(col, "name") else str(col)


def _base_frame_name(name: str) -> str:
    """Strip Featuretools join aliases: ``user_friends[user]`` → ``user_friends``."""
    if "[" in name and name.endswith("]"):
        return name.split("[", 1)[0]
    return name


def find_relationship(es: EntitySet, child: str, parent: str, fk_col: str):
    """Match by FK column + base table names (handles FT multi-FK join aliases)."""
    for r in es.relationships:
        if _col_name(r.child_column) != fk_col:
            continue
        if (
            _base_frame_name(r.child_name) == child
            and _base_frame_name(r.parent_name) == parent
        ):
            return r
    raise KeyError(f"No relationship {child}.{fk_col} -> {parent} in EntitySet")


def lower_expr(es: EntitySet, expr: FeatExpr):
    """Recursively lower one IR expression to a Featuretools feature."""
    if isinstance(expr, Col):
        if expr.column not in es[expr.table].columns:
            raise KeyError(f"Missing column {expr.table}.{expr.column}")
        return IdentityFeature(expr.table, expr.column)

    if isinstance(expr, Direct):
        base = lower_expr(es, expr.base)
        rel = find_relationship(
            es, expr.edge.child, expr.edge.parent, expr.edge.fk_col
        )
        # Always use base table names (expr.edge.*). FT may expose aliased
        # relationship names like user_friends[user], but those are not real
        # EntitySet dataframes — the relationship= / path disambiguates.
        return DirectFeature(base, expr.edge.child, relationship=rel)

    if isinstance(expr, Agg):
        base = lower_expr(es, expr.base)
        rel = find_relationship(
            es, expr.edge.child, expr.edge.parent, expr.edge.fk_col
        )
        op = expr.op.lower()
        if op not in _PRIMS:
            raise ValueError(f"Unsupported aggregator {expr.op!r}")
        prim = _PRIMS[op]()
        return AggregationFeature(
            base,
            parent_dataframe_name=expr.edge.parent,
            primitive=prim,
            relationship_path=RelationshipPath([(False, rel)]),
        )

    if isinstance(expr, PeriodAgg):
        raise TypeError(
            "PeriodAgg is executed via DuckDB hierarchical SQL, not Featuretools"
        )

    raise TypeError(type(expr))


def lower_planned(
    es: EntitySet, planned: Iterable[PlannedFeature]
) -> list[tuple[PlannedFeature, Any]]:
    """Lower planned features; preserves input order.

    Returns ``(planned, feature)`` pairs for successes only. Skips an
    expression the replica cannot name so one incompatible agg cannot abort
    the whole hop sweep.
    """
    out: list[tuple[PlannedFeature, Any]] = []
    n_skip = 0
    for p in planned:
        try:
            out.append((p, lower_expr(es, p.expr)))
        except (AssertionError, ValueError, KeyError, TypeError) as ex:
            n_skip += 1
            if n_skip <= 5:
                logger.warning("skip incompatible feature %r: %s", p.name, ex)
            continue
    if n_skip:
        logger.warning("skipped %s incompatible features", n_skip)
    return out


def entityset_from_frames(
    bundle: SchemaBundle,
    frames: dict[str, pd.DataFrame],
    *,
    target_frame: pd.DataFrame | None = None,
    entityset_id: str = "agg_hop",
) -> EntitySet:
    """
    Build a minimal EntitySet for lowering/tests.

    ``frames`` must include all non-target tables. Target is added from
    ``target_frame`` or a 1-row stub with the entity key.
    """
    es = EntitySet(id=entityset_id)
    def _logical_types(table_name: str, df: pd.DataFrame) -> dict[str, str]:
        kinds = bundle.tables[table_name].columns
        out: dict[str, str] = {}
        for c in df.columns:
            kind = kinds.get(c)
            if kind == "numeric":
                out[c] = "Double"
            elif kind == "datetime":
                out[c] = "Datetime"
            elif kind in ("categorical", "bool"):
                out[c] = "Categorical"
            elif kind == "text":
                out[c] = "NaturalLanguage"
            elif kind == "id":
                out[c] = "Categorical"
        return out

    for tname in sorted(bundle.tables.keys()):
        if tname == bundle.target_table:
            continue
        table = bundle.tables[tname]
        df = frames[tname].copy()
        pk = table.pkey
        if pk is None:
            df = df.copy()
            df["__index__"] = range(len(df))
            pk = "__index__"
        es = es.add_dataframe(
            dataframe_name=tname,
            dataframe=df,
            index=pk,
            logical_types=_logical_types(tname, df),
        )

    # relationships (sorted, skip self)
    for tname in sorted(bundle.tables.keys()):
        if tname == bundle.target_table:
            continue
        table = bundle.tables[tname]
        for fk_col in sorted((table.fkeys or {}).keys()):
            parent = table.fkeys[fk_col]
            if parent == tname:
                continue
            pk_col = bundle.tables[parent].pkey or fk_col
            es = es.add_relationship(
                parent_dataframe_name=parent,
                parent_column_name=pk_col,
                child_dataframe_name=tname,
                child_column_name=fk_col,
            )

    # target
    entity_pk = bundle.entity_pk or bundle.tables[bundle.entity_table].pkey or "primary_key"
    target_fk = bundle.target_entity_fk or entity_pk
    if target_frame is None:
        # stub: one row linking to first entity key if present
        ent = frames[bundle.entity_table]
        key_val = ent[entity_pk].iloc[0] if len(ent) else "0"
        row: dict[str, Any] = {"__target_index__": 0, target_fk: key_val}
        # include non-id target columns so Identity features lower cleanly
        for col, kind in sorted(bundle.tables[bundle.target_table].columns.items()):
            if col in row or kind == "id":
                continue
            if kind == "datetime":
                row[col] = pd.Timestamp("2020-01-01")
            elif kind == "numeric":
                row[col] = 0.0
            else:
                row[col] = "x"
        target_frame = pd.DataFrame([row])
    else:
        target_frame = target_frame.copy()
        if "__target_index__" not in target_frame.columns:
            target_frame.insert(0, "__target_index__", range(len(target_frame)))

    if target_fk not in target_frame.columns:
        raise ValueError(f"target_frame missing entity key {target_fk!r}")

    es = es.add_dataframe(
        dataframe_name=bundle.target_table,
        dataframe=target_frame,
        index="__target_index__",
        logical_types=_logical_types(bundle.target_table, target_frame),
    )
    es = es.add_relationship(
        parent_dataframe_name=bundle.entity_table,
        parent_column_name=entity_pk,
        child_dataframe_name=bundle.target_table,
        child_column_name=target_fk,
    )
    return es
