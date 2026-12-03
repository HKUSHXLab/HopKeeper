"""Hierarchical period aggregation as a general Agg variant.

For an ordinary aggregation ``INNER(child.base)`` along a timed child edge,
also plan ``OUTER_PERIOD_INNER(child.base)``:

1. bucket child rows by ``date_trunc(period, child.time)``
2. apply ``inner_op`` within each bucket (per parent key)
3. drop the current cutoff bucket (``bucket < date_trunc(period, cutoff)``)
4. apply ``outer_op`` across remaining buckets

Inner/outer ops are independent knobs; default tests use ``outer == inner``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import duckdb
import numpy as np
import pandas as pd

from .expr import Col, Direct, FeatExpr, PeriodAgg, PlannedFeature

DEFAULT_PERIODS: tuple[str, ...] = ("week", "month", "quarter", "year")
_ALLOWED_PERIODS = frozenset({"day", "week", "month", "quarter", "year"})

_SQL_AGG = {
    "max": "MAX",
    "min": "MIN",
    "mean": "AVG",
    "std": "stddev_samp",
    "count": "COUNT",
    "median": "median",
    "sum": "SUM",
}


def _qident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def unwrap_period_root(expr: FeatExpr) -> tuple[list, PeriodAgg] | None:
    """Peel ``Direct`` layers; return (direct_edges root→…, PeriodAgg) or None."""
    directs: list = []
    cur = expr
    while isinstance(cur, Direct):
        directs.append(cur.edge)
        cur = cur.base
    if isinstance(cur, PeriodAgg):
        return directs, cur
    return None


def sql_agg_expr(op: str, value_sql: str) -> str:
    op = op.lower()
    if op not in _SQL_AGG:
        raise ValueError(f"unsupported period aggregator {op!r}")
    if op == "count":
        if value_sql.strip() == "*":
            return "COUNT(*)::DOUBLE"
        return f"COUNT({value_sql})::DOUBLE"
    return f"{_SQL_AGG[op]}({value_sql})"


def period_value_sql(period_agg: PeriodAgg) -> str:
    """SQL expression for the leaf value on the child table alias ``c``."""
    base = period_agg.base
    if not isinstance(base, Col):
        raise NotImplementedError(
            f"PeriodAgg execution currently supports Col bases, got {type(base).__name__}"
        )
    if period_agg.inner_op == "count" and base.kind == "id":
        return "*"
    return f"TRY_CAST(c.{_qident(base.column)} AS DOUBLE)"


def build_period_sql(
    *,
    period_agg: PeriodAgg,
    direct_edges: Sequence,
    target_table: str,
    target_index_col: str,
    cutoff_col: str,
    parent_pk: str,
) -> str:
    """DuckDB SQL returning ``__target_index__``, ``feat`` for one PeriodAgg."""
    period = period_agg.period
    edge = period_agg.edge
    child, fk, tcol = edge.child, edge.fk_col, period_agg.time_col
    inner = sql_agg_expr(period_agg.inner_op, period_value_sql(period_agg))
    if period_agg.outer_op == "count":
        outer = "COUNT(b.v)::DOUBLE"
    else:
        outer = sql_agg_expr(period_agg.outer_op, "b.v")

    # ``direct_edges``: Direct chain from the feature root toward PeriodAgg.
    # Each Direct places a parent feature onto a child: join parent via child.fk.
    joins: list[str] = []
    cur_alias = "t"
    for i, de in enumerate(direct_edges):
        parent_alias = f"p{i}"
        joins.append(
            f"LEFT JOIN {_qident(de.parent)} {parent_alias}\n"
            f"  ON {parent_alias}.{_qident(de.pk_col)} = "
            f"{cur_alias}.{_qident(de.fk_col)}"
        )
        cur_alias = parent_alias

    if direct_edges:
        # After Directs, ``cur_alias`` is PeriodAgg's parent table.
        parent_join = f"b.parent_id = {cur_alias}.{_qident(parent_pk)}"
    else:
        # PeriodAgg defined directly on target: child FKs to target.
        parent_join = f"b.parent_id = t.{_qident(fk)}"

    qtcol = _qident(tcol)
    sql = f"""
    WITH buckets AS (
      SELECT
        c.{_qident(fk)} AS parent_id,
        date_trunc('{period}', c.{qtcol}) AS bucket,
        {inner} AS v
      FROM {_qident(child)} c
      GROUP BY 1, 2
    )
    SELECT
      t.{_qident(target_index_col)} AS {_qident(target_index_col)},
      {outer} AS feat
    FROM {_qident(target_table)} t
    {chr(10).join(joins)}
    LEFT JOIN buckets b
      ON {parent_join}
     AND b.bucket < date_trunc('{period}', t.{_qident(cutoff_col)})
    GROUP BY t.{_qident(target_index_col)}
    """
    return sql


def compute_period_features_for_planned(
    con: duckdb.DuckDBPyConnection,
    planned: Iterable[PlannedFeature],
    *,
    target_table: str = "__target__",
    target_index_col: str = "__target_index__",
    cutoff_col: str,
    parent_pk_lookup: dict[str, str],
) -> pd.DataFrame:
    """Compute target PeriodAgg columns (IR names, no depth prefix)."""
    index_df = con.execute(
        f"SELECT {_qident(target_index_col)} FROM {_qident(target_table)} "
        f"ORDER BY {_qident(target_index_col)}"
    ).df()
    n = len(index_df)
    cols: dict[str, np.ndarray] = {}
    for p in planned:
        wrapped = unwrap_period_root(p.expr)
        if wrapped is None:
            continue
        directs, pagg = wrapped
        if not isinstance(pagg.base, Col):
            continue
        parent_pk = parent_pk_lookup.get(pagg.edge.parent) or pagg.edge.pk_col
        sql = build_period_sql(
            period_agg=pagg,
            direct_edges=directs,
            target_table=target_table,
            target_index_col=target_index_col,
            cutoff_col=cutoff_col,
            parent_pk=parent_pk,
        )
        feat = con.execute(sql).df()
        merged = index_df.merge(feat, on=target_index_col, how="left")
        if len(merged) != n:
            raise RuntimeError(
                f"period feature row mismatch for {p.name}: {len(merged)} vs {n}"
            )
        cols[p.name] = merged["feat"].to_numpy()
    out = pd.DataFrame(cols)
    out[target_index_col] = index_df[target_index_col].to_numpy()
    return out


def validate_periods(periods: Iterable[str]) -> tuple[str, ...]:
    out = tuple(p.lower() for p in periods)
    for p in out:
        if p not in _ALLOWED_PERIODS:
            raise ValueError(f"unsupported period {p!r}")
    return out
