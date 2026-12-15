"""Feature objects that FastDFS ``rf2sql`` walks.

Every relationship step is ``table[fk]``. The foreign-key column is always
included, including when the child has only one foreign key to that parent,
so two paths from the same child cannot share a name.

- A column is its own name.
- A direct copy is ``parent[fk].base``.
- An aggregation is ``NAME(child[fk].base)``.
- ``Count`` omits the column and names the child: ``COUNT(child[fk])``.

Names have no ``d{depth}__`` prefix. That prefix is added when the column is
materialized.
"""

from __future__ import annotations

from typing import Iterable


class PrimitiveBase:
    """Marker for a column or a direct copy. Not an aggregation."""

    name = "identity"


class AggregationPrimitive(PrimitiveBase):
    """An aggregation. The name is ``NAME(child[fk].base)``."""

    name = "aggregation"

    def get_args_string(self) -> str:
        # Primitives are built with their default arguments, and those
        # arguments are omitted from the name.
        return ""

    def generate_name(
        self,
        base_feature_names: list[str],
        relationship_path_name: str,
        parent_dataframe_name: str,
        where_str: str,
        use_prev_str: str,
    ) -> str:
        base_features_str = ", ".join(base_feature_names)
        return "%s(%s.%s%s%s%s)" % (
            self.name.upper(),
            relationship_path_name,
            base_features_str,
            where_str,
            use_prev_str,
            self.get_args_string(),
        )


class Count(AggregationPrimitive):
    """Count names the child and omits the column: ``COUNT(child[fk])``."""

    name = "count"

    def generate_name(
        self,
        base_feature_names,
        relationship_path_name,
        parent_dataframe_name,
        where_str,
        use_prev_str,
    ) -> str:
        return "COUNT(%s%s%s)" % (relationship_path_name, where_str, use_prev_str)


class Max(AggregationPrimitive):
    name = "max"


class Min(AggregationPrimitive):
    name = "min"


class Mean(AggregationPrimitive):
    name = "mean"


class Sum(AggregationPrimitive):
    name = "sum"


class Std(AggregationPrimitive):
    name = "std"


class Mode(AggregationPrimitive):
    name = "mode"


class NumUnique(AggregationPrimitive):
    name = "num_unique"


class All(AggregationPrimitive):
    name = "all"


class Any(AggregationPrimitive):
    name = "any"


class NumTrue(AggregationPrimitive):
    name = "num_true"


class PercentTrue(AggregationPrimitive):
    name = "percent_true"


class _Column:
    def __init__(self, name: str):
        self.name = name


class _Frame:
    def __init__(self, name: str, columns: Iterable[str], index: str):
        self.name = name
        self.columns = list(columns)
        self.index = index


class EntitySet:
    """Tables and foreign keys used while lowering a plan.

    It keeps dataframe columns and one ``Relationship`` per foreign key.
    """

    def __init__(self, id: str = "agg_hop"):
        self.id = id
        self._frames: dict[str, _Frame] = {}
        self.relationships: list[Relationship] = []

    def __getitem__(self, name: str) -> _Frame:
        return self._frames[name]

    def add_dataframe(
        self,
        dataframe_name: str,
        dataframe,
        index: str,
        logical_types=None,
    ) -> EntitySet:
        del logical_types
        self._frames[dataframe_name] = _Frame(dataframe_name, dataframe.columns, index)
        return self

    def add_relationship(
        self,
        parent_dataframe_name: str,
        parent_column_name: str,
        child_dataframe_name: str,
        child_column_name: str,
    ) -> EntitySet:
        self.relationships.append(
            Relationship(
                self,
                parent_dataframe_name,
                parent_column_name,
                child_dataframe_name,
                child_column_name,
            )
        )
        return self


class Relationship:
    """One foreign key. Both ends are named ``table[fk]``."""

    def __init__(
        self,
        entityset: EntitySet,
        parent_dataframe_name: str,
        parent_column_name: str,
        child_dataframe_name: str,
        child_column_name: str,
    ):
        self.entityset = entityset
        self._parent_dataframe_name = parent_dataframe_name
        self._child_dataframe_name = child_dataframe_name
        self._parent_column_name = parent_column_name
        self._child_column_name = child_column_name
        self.parent_column = _Column(parent_column_name)
        self.child_column = _Column(child_column_name)

    @property
    def parent_name(self) -> str:
        return "%s[%s]" % (self._parent_dataframe_name, self._child_column_name)

    @property
    def child_name(self) -> str:
        return "%s[%s]" % (self._child_dataframe_name, self._child_column_name)

    def __repr__(self) -> str:
        return "<Relationship: %s.%s -> %s.%s>" % (
            self._child_dataframe_name,
            self._child_column_name,
            self._parent_dataframe_name,
            self._parent_column_name,
        )


class RelationshipPath:
    """Ordered relationship steps. The path name joins each step with ``.``.

    Each step is ``(is_forward, relationship)``. Direct features use a forward
    step (child looks up the parent). Aggregation features use a backward step.
    """

    def __init__(self, relationships_with_direction):
        self._relationships_with_direction = list(relationships_with_direction)

    @property
    def name(self) -> str:
        names = [_direction_name(is_forward, r) for is_forward, r in self._relationships_with_direction]
        return ".".join(names)

    def __getitem__(self, index):
        return self._relationships_with_direction[index]

    def __len__(self) -> int:
        return len(self._relationships_with_direction)


def _direction_name(is_forward: bool, relationship: Relationship) -> str:
    if is_forward:
        return relationship.parent_name
    return relationship.child_name


class FeatureBase:
    """A column, a direct copy, or an aggregation. ``get_name()`` is cached."""

    def __init__(
        self,
        dataframe_name: str,
        base_features: list[FeatureBase],
        relationship_path: RelationshipPath,
        primitive,
    ):
        self.dataframe_name = dataframe_name
        self.base_features = list(base_features)
        self.relationship_path = relationship_path
        self.primitive = primitive
        self._name: str | None = None

    def generate_name(self) -> str:
        raise NotImplementedError

    def get_name(self) -> str:
        if not self._name:
            self._name = self.generate_name()
        return self._name

    def get_dependencies(self, deep: bool = False, ignored=None) -> list[FeatureBase]:
        deps = [d for d in self.base_features]
        if deep:
            for dep in deps[:]:
                deps += dep.get_dependencies(deep=True, ignored=ignored)
        return deps

    def get_depth(self, stop_at=None) -> int:
        max_depth = 0
        for dep in self.get_dependencies(deep=True):
            max_depth = max(dep.get_depth(stop_at=stop_at), max_depth)
        return max_depth + 1

    def relationship_path_name(self) -> str:
        return self.relationship_path.name

    def __repr__(self) -> str:
        return "<%s: %s>" % (type(self).__name__, self.get_name())


class IdentityFeature(FeatureBase):
    """A column. The name is the column name. Depth 0."""

    def __init__(self, dataframe_name: str, column_name: str):
        self.column_name = column_name
        super().__init__(
            dataframe_name,
            [],
            RelationshipPath([]),
            PrimitiveBase(),
        )

    def generate_name(self) -> str:
        return self.column_name

    def get_depth(self, stop_at=None) -> int:
        return 0


class DirectFeature(FeatureBase):
    """A direct copy. The name is ``parent[fk].base``.

    The relationship step is forward: the feature lives on the child and
    copies a feature from the parent.
    """

    def __init__(self, base_feature: FeatureBase, child_dataframe_name: str, relationship: Relationship):
        self.parent_dataframe_name = base_feature.dataframe_name
        super().__init__(
            child_dataframe_name,
            [base_feature],
            RelationshipPath([(True, relationship)]),
            PrimitiveBase(),
        )

    def generate_name(self) -> str:
        return "%s.%s" % (self.relationship_path_name(), self.base_features[0].get_name())


class AggregationFeature(FeatureBase):
    """An aggregation. The child is always qualified by the foreign key.

    The relationship step is backward: the feature lives on the parent and
    aggregates a feature from the child. A typical name is
    ``MEAN(orders[uid].qty)``.
    """

    def __init__(
        self,
        base_feature: FeatureBase,
        parent_dataframe_name: str,
        primitive: AggregationPrimitive,
        relationship_path: RelationshipPath,
    ):
        self.child_dataframe_name = base_feature.dataframe_name
        self.parent_dataframe_name = parent_dataframe_name
        super().__init__(
            parent_dataframe_name,
            [base_feature],
            relationship_path,
            primitive,
        )

    def relationship_path_name(self) -> str:
        return self.relationship_path.name

    def generate_name(self) -> str:
        return self.primitive.generate_name(
            base_feature_names=[bf.get_name() for bf in self.base_features],
            relationship_path_name=self.relationship_path_name(),
            parent_dataframe_name=self.parent_dataframe_name,
            where_str="",
            use_prev_str="",
        )

