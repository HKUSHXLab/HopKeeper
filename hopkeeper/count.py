"""Scalable agg_hop feature counting for any hop / any schema."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

from .graph import RelGraph
from .planner import (
    DEFAULT_AGGS,
    AggHopPlanner,
    ColKind,
    FeatureSpec,
)
from .schema import SchemaBundle, graph_from_schema_bundle, schema_bundle_from_relbench

PathMode = Literal["multipath", "unique_hop_table", "bfs_table"]


@dataclass(frozen=True)
class CountSummary:
    agg_hop: int
    mode: PathMode
    total: int
    by_hop: dict[int, int]
    by_end_table: dict[str, int]
    # multipath: number of walks of length h ending at table
    walk_ends: dict[tuple[int, str], int] | None = None
    aggregators: tuple[str, ...] = DEFAULT_AGGS

    def to_dict(self) -> dict:
        return {
            "agg_hop": self.agg_hop,
            "mode": self.mode,
            "total": self.total,
            "by_hop": dict(sorted(self.by_hop.items())),
            "by_end_table": dict(sorted(self.by_end_table.items())),
            "walk_ends": (
                {f"h{h}:{t}": c for (h, t), c in sorted(self.walk_ends.items())}
                if self.walk_ends
                else None
            ),
            "aggregators": list(self.aggregators),
        }


def _aggs_for_kind(
    kind: ColKind,
    aggregators: tuple[str, ...],
    *,
    datetime_as_numeric: bool = True,
) -> list[str]:
    aggs = set(aggregators)
    order = [a for a in aggregators if a != "count"]
    if kind == "numeric" or (kind == "datetime" and datetime_as_numeric):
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
    return []


def features_per_table(
    schema: dict[str, dict[str, ColKind]],
    table: str,
    aggregators: tuple[str, ...],
    *,
    datetime_as_numeric: bool = True,
) -> int:
    """How many agg features one walk ending at ``table`` contributes."""
    n = 1 if "count" in aggregators else 0
    for _col, kind in schema.get(table, {}).items():
        if kind == "id":
            continue
        n += len(
            _aggs_for_kind(kind, aggregators, datetime_as_numeric=datetime_as_numeric)
        )
    return n


def passthrough_count(schema: dict[str, dict[str, ColKind]], target_table: str) -> int:
    return sum(
        1 for _c, k in schema.get(target_table, {}).items() if k != "id"
    )


def walk_end_counts(graph: RelGraph, root: str, max_hops: int) -> dict[tuple[int, str], int]:
    """
    DP: number of walks of exact length h ending at node.

    O(H * |E|) time, scalable for large H (avoids enumerating walks).
    """
    # ways[h][node]
    ways: list[dict[str, int]] = [defaultdict(int) for _ in range(max_hops + 1)]
    ways[0][root] = 1
    for h in range(max_hops):
        for u, cu in ways[h].items():
            if cu == 0:
                continue
            for v, _ in graph.neighbors(u):
                ways[h + 1][v] += cu
    out: dict[tuple[int, str], int] = {}
    for h in range(1, max_hops + 1):
        for node, c in sorted(ways[h].items()):
            if c:
                out[(h, node)] = c
    return out


def count_agg_hop(
    bundle: SchemaBundle,
    agg_hop: int,
    *,
    mode: PathMode = "multipath",
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
    datetime_as_numeric: bool = True,
) -> CountSummary:
    """
    Count features for any schema / hop.

    Modes
    -----
    multipath:
        Each walk of length 1..H contributes features for its end table.
        Counted via DP (no walk materialization).
    unique_hop_table:
        At most one contribution per (h, end_table) if some walk exists.
    bfs_table:
        Each table at BFS distance d in 1..H contributes once (at hop d).
    """
    if agg_hop < 0:
        raise ValueError(agg_hop)
    graph = graph_from_schema_bundle(bundle)
    schema = bundle.column_kinds()
    target = bundle.target_table

    by_hop: Counter[int] = Counter()
    by_end: Counter[str] = Counter()
    walk_ends: dict[tuple[int, str], int] | None = None

    pt = passthrough_count(schema, target)
    by_hop[0] += pt
    by_end[target] += pt

    fpt = {
        t: features_per_table(
            schema, t, aggregators, datetime_as_numeric=datetime_as_numeric
        )
        for t in schema
    }

    if mode == "multipath":
        walk_ends = walk_end_counts(graph, target, agg_hop)
        for (h, end), nwalks in walk_ends.items():
            add = nwalks * fpt.get(end, 0)
            by_hop[h] += add
            by_end[end] += add
    elif mode == "unique_hop_table":
        walk_ends = walk_end_counts(graph, target, agg_hop)
        seen_ht: set[tuple[int, str]] = set()
        for (h, end), nwalks in walk_ends.items():
            if nwalks <= 0 or (h, end) in seen_ht:
                continue
            seen_ht.add((h, end))
            add = fpt.get(end, 0)
            by_hop[h] += add
            by_end[end] += add
    elif mode == "bfs_table":
        dist = graph.distances(target)
        for end, d in dist.items():
            if 1 <= d <= agg_hop:
                add = fpt.get(end, 0)
                by_hop[d] += add
                by_end[end] += add
    else:
        raise ValueError(mode)

    total = sum(by_hop.values())
    return CountSummary(
        agg_hop=agg_hop,
        mode=mode,
        total=total,
        by_hop=dict(by_hop),
        by_end_table=dict(by_end),
        walk_ends=walk_ends,
        aggregators=aggregators,
    )


def plan_agg_hop(
    bundle: SchemaBundle,
    agg_hop: int,
    *,
    mode: PathMode = "multipath",
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
    datetime_as_numeric: bool = True,
) -> list[FeatureSpec]:
    """Materialize feature specs (use count_agg_hop for large-H counting)."""
    graph = graph_from_schema_bundle(bundle)
    multipath = mode == "multipath"
    if mode == "bfs_table":
        # emulate bfs by planning unique at hop=distance only via filtered walks
        planner = AggHopPlanner(
            graph=graph,
            schema=bundle.column_kinds(),
            target_table=bundle.target_table,
            aggregators=aggregators,
            multipath=False,
            datetime_as_numeric=datetime_as_numeric,
        )
        dist = graph.distances(bundle.target_table)
        specs = planner.plan(agg_hop)
        return [s for s in specs if s.hops == 0 or dist.get(s.end_table) == s.hops]
    planner = AggHopPlanner(
        graph=graph,
        schema=bundle.column_kinds(),
        target_table=bundle.target_table,
        aggregators=aggregators,
        multipath=multipath,
        datetime_as_numeric=datetime_as_numeric,
    )
    return planner.plan(agg_hop)


def count_relbench(
    dataset: str,
    task_name: str,
    agg_hop: int,
    *,
    mode: PathMode = "multipath",
    aggregators: tuple[str, ...] = DEFAULT_AGGS,
    split: str = "train",
) -> CountSummary:
    """Convenience: load RelBench dataset/task and count."""
    from relbench.datasets import get_dataset
    from relbench.tasks import get_task

    ds = get_dataset(dataset, download=False)
    task = get_task(dataset, task_name, download=False)
    table = task.get_table(split)
    db = ds.get_db()
    bundle = schema_bundle_from_relbench(db, task, table)
    return count_agg_hop(bundle, agg_hop, mode=mode, aggregators=aggregators)
