"""Schema descriptions for any relational DB (RelBench or generic)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import pandas as pd

from .planner import ColKind, classify_columns


@dataclass(frozen=True)
class TableSchema:
    name: str
    columns: dict[str, ColKind]  # col -> kind
    pkey: str | None = None
    fkeys: dict[str, str] | None = None  # fk_col -> pk_table
    time_col: str | None = None


@dataclass(frozen=True)
class SchemaBundle:
    """Full RDB schema + target/entity linkage for agg_hop planning."""

    tables: dict[str, TableSchema]
    entity_table: str
    target_table: str = "__target__"
    entity_pk: str | None = None
    # Column on target that FKs to entity (may differ from entity_pk, e.g. event: user → user_id).
    target_entity_fk: str | None = None

    def column_kinds(self) -> dict[str, dict[str, ColKind]]:
        return {n: dict(t.columns) for n, t in self.tables.items()}

    def time_col(self, table: str) -> str | None:
        t = self.tables.get(table)
        return None if t is None else t.time_col


def schema_bundle_from_frames(
    frames: Mapping[str, pd.DataFrame],
    *,
    entity_table: str,
    fkeys: Mapping[str, Mapping[str, str]],
    pkeys: Mapping[str, str | None] | None = None,
    time_cols: Mapping[str, str] | None = None,
    target_frame: pd.DataFrame | None = None,
    target_table: str = "__target__",
    target_id_cols: Iterable[str] = (),
) -> SchemaBundle:
    """
    Build a schema from arbitrary dataframes.

    Parameters
    ----------
    frames:
        name -> dataframe for DB tables (not including target).
    fkeys:
        table -> {fk_col: pk_table}.
    pkeys:
        table -> primary key column (optional; inferred none).
    target_frame:
        label/cutoff table; if None, target has no passthrough cols.
    """
    pkeys = dict(pkeys or {})
    time_cols = dict(time_cols or {})
    tables: dict[str, TableSchema] = {}
    for name in sorted(frames.keys()):
        fk = dict(fkeys.get(name, {}))
        pk = pkeys.get(name)
        cols = classify_columns(frames[name], pkey=pk, fkeys=fk)
        tables[name] = TableSchema(
            name=name,
            columns=cols,
            pkey=pk,
            fkeys=fk,
            time_col=time_cols.get(name),
        )

    if target_frame is not None:
        tcols = classify_columns(
            target_frame, pkey=None, fkeys=None, extra_id_cols=list(target_id_cols)
        )
        tables[target_table] = TableSchema(
            name=target_table,
            columns=tcols,
            pkey=None,
            fkeys=None,
            time_col=time_cols.get(target_table),
        )
    else:
        tables[target_table] = TableSchema(
            name=target_table, columns={}, pkey=None, fkeys=None
        )

    entity_pk = pkeys.get(entity_table) or tables[entity_table].pkey
    return SchemaBundle(
        tables=tables,
        entity_table=entity_table,
        target_table=target_table,
        entity_pk=entity_pk,
        target_entity_fk=None,
    )


def schema_bundle_from_relbench(db, task, train_table, *, target_table: str = "__target__") -> SchemaBundle:
    frames = {n: db.table_dict[n].df for n in db.table_dict}
    fkeys = {
        n: dict(db.table_dict[n].fkey_col_to_pkey_table or {}) for n in db.table_dict
    }
    pkeys = {n: db.table_dict[n].pkey_col for n in db.table_dict}
    time_cols = {
        n: t.time_col
        for n, t in db.table_dict.items()
        if getattr(t, "time_col", None)
    }
    if getattr(task, "time_col", None):
        time_cols[target_table] = task.time_col
    return schema_bundle_from_frames(
        frames,
        entity_table=task.entity_table,
        fkeys=fkeys,
        pkeys=pkeys,
        time_cols=time_cols,
        target_frame=train_table.df,
        target_table=target_table,
        target_id_cols=[task.entity_col, task.target_col],
    )


def graph_from_schema_bundle(bundle: SchemaBundle):
    """Deterministic PK–FK graph including synthetic target→entity edge."""
    from .graph import Edge, RelGraph
    from collections import defaultdict

    edges: list[Edge] = []
    entity = bundle.tables[bundle.entity_table]
    pk = bundle.entity_pk or entity.pkey or "primary_key"
    edges.append(Edge.make(bundle.target_table, pk, bundle.entity_table, pk))

    for tname in sorted(bundle.tables.keys()):
        if tname == bundle.target_table:
            continue
        table = bundle.tables[tname]
        for fk_col in sorted((table.fkeys or {}).keys()):
            pk_table = table.fkeys[fk_col]
            pk_col = (
                bundle.tables[pk_table].pkey
                if pk_table in bundle.tables
                else fk_col
            ) or fk_col
            edges.append(Edge.make(tname, fk_col, pk_table, pk_col))

    uniq = sorted(set(edges))
    nodes = sorted(bundle.tables.keys())
    adj: dict[str, list] = defaultdict(list)
    for e in uniq:
        adj[e.fk_table].append((e.pk_table, e))
        adj[e.pk_table].append((e.fk_table, e))
    for n in nodes:
        adj[n] = sorted(adj.get(n, []), key=lambda x: (x[0], x[1]))
    return RelGraph(nodes=nodes, adj=dict(adj))
