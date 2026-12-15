"""Column kinds, aggregator sets, and the undirected walk counter.

The feature matrix is planned by ``directed_plan.plan_directed``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal

import pandas as pd

from .graph import RelGraph, graph_from_relbench_db

AggName = Literal[
    "max",
    "min",
    "mean",
    "sum",
    "std",
    "count",
    "mode",
    "num_unique",
    "all",
    "any",
    "num_true",
    "percent_true",
    "passthrough",
]
ColKind = Literal["numeric", "datetime", "categorical", "bool", "text", "id"]

# max/min/num_unique on numbers, mode/num_unique on categories.
DEFAULT_AGGS: tuple[str, ...] = ("max", "min", "num_unique", "mode")

# Numeric mean/std/count plus categorical mode. This is the set used to build matrices.
STANDARD_AGGS: tuple[str, ...] = ("max", "min", "mean", "std", "count", "mode")


@dataclass(frozen=True, order=True)
class FeatureSpec:
    """One planned feature."""

    name: str
    hops: int
    path: tuple[str, ...]
    end_table: str
    column: str | None  # None for relationship COUNT
    agg: AggName
    kind: ColKind | Literal["relationship"] = "numeric"


@dataclass
class AggHopPlanner:
    """
    Plan features for agg_hop = H from a target root.

    Semantics
    ---------
    - Root is the target table (label rows), linked to ``entity_table``.
    - A walk of length h uses h undirected PK–FK edges.
    - ``multipath=True``: each walk of length 1..H ending at table T contributes
      its own per-column aggregations on T.
    - ``multipath=False``: unique (h, end_table) only (first walk in sorted DFS).
    - Target hop-0 columns are passthrough (no agg), excluding id/label keys.

    Aggregator applicability (given ``aggregators`` filter):
    - numeric / datetime: ``max``, ``min``, ``num_unique`` (and ``mean``/``sum``/``std`` if enabled)
    - categorical: ``mode``, ``num_unique``
    - ``count`` (if enabled): one relationship-level COUNT per walk end
    """

    graph: RelGraph
    schema: dict[str, dict[str, ColKind]]  # table -> col -> kind
    target_table: str = "__target__"
    aggregators: tuple[str, ...] = DEFAULT_AGGS
    multipath: bool = True
    datetime_as_numeric: bool = True

    def plan(self, agg_hop: int) -> list[FeatureSpec]:
        if agg_hop < 0:
            raise ValueError(agg_hop)
        specs: list[FeatureSpec] = []
        # hop-0 passthrough on target
        for col in sorted(self.schema.get(self.target_table, {})):
            kind = self.schema[self.target_table][col]
            if kind == "id":
                continue
            specs.append(
                FeatureSpec(
                    name=f"h0__{self.target_table}.{col}",
                    hops=0,
                    path=(self.target_table,),
                    end_table=self.target_table,
                    column=col,
                    agg="passthrough",
                    kind=kind,
                )
            )

        walks = self.graph.walks(self.target_table, agg_hop)
        seen: set[tuple[Any, ...]] = set()
        for walk in walks:
            h = len(walk) - 1
            if h == 0:
                continue
            end = walk[-1]
            key = (h, end, walk) if self.multipath else (h, end)
            if key in seen:
                continue
            seen.add(key)
            specs.extend(self._specs_for_end(walk, end, h))
        return sorted(specs)

    def _specs_for_end(self, walk: tuple[str, ...], end: str, h: int) -> list[FeatureSpec]:
        path_tag = "__".join(walk)
        out: list[FeatureSpec] = []
        if "count" in self.aggregators:
            out.append(
                FeatureSpec(
                    name=f"h{h}__{path_tag}__COUNT",
                    hops=h,
                    path=walk,
                    end_table=end,
                    column=None,
                    agg="count",
                    kind="relationship",
                )
            )
        cols = self.schema.get(end, {})
        for col in sorted(cols):
            kind = cols[col]
            if kind == "id":
                continue
            for agg in self._aggs_for_kind(kind):
                out.append(
                    FeatureSpec(
                        name=f"h{h}__{path_tag}__{agg.upper()}_{col}",
                        hops=h,
                        path=walk,
                        end_table=end,
                        column=col,
                        agg=agg,  # type: ignore[arg-type]
                        kind=kind,
                    )
                )
        return out

    def _aggs_for_kind(self, kind: ColKind) -> list[str]:
        aggs = set(self.aggregators)
        # preserve aggregator declaration order
        order = [a for a in self.aggregators if a != "count"]
        if kind == "numeric" or (kind == "datetime" and self.datetime_as_numeric):
            allowed = {"max", "min", "mean", "sum", "std", "num_unique"}
            return [a for a in order if a in allowed and a in aggs]
        if kind == "datetime":
            allowed = {"max", "min", "num_unique"}
            return [a for a in order if a in allowed and a in aggs]
        if kind == "categorical":
            allowed = {"mode", "num_unique"}
            return [a for a in order if a in allowed and a in aggs]
        if kind == "bool":
            allowed = {"mode", "num_unique", "all", "any", "num_true", "percent_true"}
            return [a for a in order if a in allowed and a in aggs]
        # text has no column aggregation. count is relationship-level.
        return []

def classify_columns(
    df: pd.DataFrame,
    *,
    pkey: str | None,
    fkeys: dict[str, str] | None,
    extra_id_cols: Iterable[str] | None = None,
) -> dict[str, ColKind]:
    ignore = set()
    if pkey:
        ignore.add(pkey)
    if fkeys:
        ignore |= set(fkeys)
    if extra_id_cols:
        ignore |= set(extra_id_cols)
    out: dict[str, ColKind] = {}
    for c in df.columns:
        if c in ignore:
            out[c] = "id"
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            out[c] = "bool"
        elif pd.api.types.is_numeric_dtype(s):
            out[c] = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(s):
            out[c] = "datetime"
        else:
            out[c] = "categorical"
    return out


def schema_from_relbench(
    db,
    task,
    train_table,
    *,
    target_name: str = "__target__",
) -> dict[str, dict[str, ColKind]]:
    schema: dict[str, dict[str, ColKind]] = {}
    for tname in sorted(db.table_dict.keys()):
        table = db.table_dict[tname]
        schema[tname] = classify_columns(
            table.df,
            pkey=table.pkey_col,
            fkeys=table.fkey_col_to_pkey_table,
        )
    # target frame: drop label + entity key as ids; keep time as datetime/numeric
    tdf = train_table.df
    schema[target_name] = classify_columns(
        tdf,
        pkey=None,
        fkeys=None,
        extra_id_cols=[task.entity_col, task.target_col],
    )
    return schema


def plan_agg_hop_features(
    db,
    task,
    train_table,
    *,
    agg_hop: int,
    multipath: bool = True,
    target_name: str = "__target__",
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
) -> list[FeatureSpec]:
    graph = graph_from_relbench_db(db, target_name=target_name, entity_table=task.entity_table)
    schema = schema_from_relbench(db, task, train_table, target_name=target_name)
    planner = AggHopPlanner(
        graph=graph,
        schema=schema,
        target_table=target_name,
        aggregators=aggregators,
        multipath=multipath,
    )
    return planner.plan(agg_hop)
