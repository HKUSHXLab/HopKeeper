"""Undirected PK–FK graph over a RelBench-style database."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, order=True)
class Edge:
    """Undirected FK edge stored with canonical endpoint order for determinism."""

    left: str
    right: str
    fk_table: str
    fk_col: str
    pk_table: str
    pk_col: str

    @staticmethod
    def make(fk_table: str, fk_col: str, pk_table: str, pk_col: str) -> "Edge":
        left, right = sorted((fk_table, pk_table))
        return Edge(
            left=left,
            right=right,
            fk_table=fk_table,
            fk_col=fk_col,
            pk_table=pk_table,
            pk_col=pk_col,
        )

    def other(self, node: str) -> str:
        if node == self.fk_table:
            return self.pk_table
        if node == self.pk_table:
            return self.fk_table
        raise KeyError(node)


@dataclass
class RelGraph:
    """Sorted adjacency for deterministic walk expansion."""

    nodes: list[str]
    # node -> sorted list of (neighbor, edge)
    adj: dict[str, list[tuple[str, Edge]]]

    def neighbors(self, node: str) -> list[tuple[str, Edge]]:
        return self.adj.get(node, [])

    def distances(self, root: str) -> dict[str, int]:
        dist = {root: 0}
        q: deque[str] = deque([root])
        while q:
            u = q.popleft()
            for v, _ in self.neighbors(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return dist

    def walks(self, root: str, max_hops: int) -> list[tuple[str, ...]]:
        """All walks of length 0..max_hops (nodes may repeat). Deterministic DFS."""
        out: list[tuple[str, ...]] = []

        def dfs(path: list[str]) -> None:
            out.append(tuple(path))
            if len(path) - 1 >= max_hops:
                return
            for v, _ in self.neighbors(path[-1]):
                dfs(path + [v])

        dfs([root])
        return out


def graph_from_relbench_db(db, *, target_name: str = "__target__", entity_table: str) -> RelGraph:
    """Build graph: target -- entity_table, plus all RelBench fkey edges."""
    edges: list[Edge] = []
    # synthetic target → entity (pkey)
    entity = db.table_dict[entity_table]
    pk = entity.pkey_col or "primary_key"
    edges.append(Edge.make(target_name, pk, entity_table, pk))

    for tname in sorted(db.table_dict.keys()):
        table = db.table_dict[tname]
        fkeys = table.fkey_col_to_pkey_table or {}
        for fk_col in sorted(fkeys.keys()):
            pk_table = fkeys[fk_col]
            pk_col = db.table_dict[pk_table].pkey_col or fk_col
            edges.append(Edge.make(tname, fk_col, pk_table, pk_col))

    # dedupe while keeping sort
    uniq = sorted(set(edges))
    nodes = sorted({target_name, *db.table_dict.keys()})
    adj: dict[str, list[tuple[str, Edge]]] = defaultdict(list)
    for e in uniq:
        adj[e.fk_table].append((e.pk_table, e))
        adj[e.pk_table].append((e.fk_table, e))
    for n in nodes:
        adj[n] = sorted(adj[n], key=lambda x: (x[0], x[1]))
    return RelGraph(nodes=nodes, adj=dict(adj))


def graph_from_edge_list(
    pairs: Iterable[tuple[str, str]], *, nodes: Iterable[str] | None = None
) -> RelGraph:
    """Test helper: undirected pairs (a,b)."""
    edges = [Edge.make(a, "fk", b, "pk") for a, b in pairs]
    uniq = sorted(set(edges))
    node_set = set(nodes) if nodes is not None else set()
    for e in uniq:
        node_set.add(e.fk_table)
        node_set.add(e.pk_table)
    adj: dict[str, list[tuple[str, Edge]]] = defaultdict(list)
    for e in uniq:
        adj[e.fk_table].append((e.pk_table, e))
        adj[e.pk_table].append((e.fk_table, e))
    for n in node_set:
        adj[n] = sorted(adj[n], key=lambda x: (x[0], x[1]))
    return RelGraph(nodes=sorted(node_set), adj=dict(adj))
