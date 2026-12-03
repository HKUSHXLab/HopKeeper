"""Feature objects that FastDFS ``dfs2sql`` walks.

Taken from Featuretools 1.31, narrowed to the objects HopKeeper builds:

- ``feature_base.py``: ``FeatureBase.get_name``, ``get_depth``, ``get_dependencies``;
  ``IdentityFeature``; ``DirectFeature``; ``AggregationFeature.generate_name``
- ``entityset/relationship.py``: ``Relationship``, ``RelationshipPath``, and the
  ``parent[fk]`` alias used when two foreign keys share the same parent
- ``primitives/base/aggregation_primitive_base.py``: ``NAME(child.column)``,
  and ``Count.generate_name`` which omits the column (``COUNT(child)``)

Names match Featuretools for one base feature, no ``where`` clause, no
``use_previous``, and default primitive arguments. FastDFS on the ``hopkeeper``
branch reads these objects instead of importing Featuretools for this path.
"""

from __future__ import annotations

from typing import Iterable


class PrimitiveBase:
    """Marker for a column or a direct copy. Not an aggregation."""

    name = "identity"


class AggregationPrimitive(PrimitiveBase):
    """Taken from ``featuretools.primitives.base.AggregationPrimitive``."""

    name = "aggregation"

    def get_args_string(self) -> str:
        # HopKeeper constructs primitives with Featuretools' default arguments,
        # and Featuretools omits arguments that equal their default.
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
    """Taken from ``featuretools.primitives.Count``."""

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


class Std(AggregationPrimitive):
    name = "std"


class Mode(AggregationPrimitive):
    name = "mode"


class NumUnique(AggregationPrimitive):
    name = "num_unique"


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

    Taken from the slice of ``featuretools.EntitySet`` that naming and
    relationship lookup need: dataframe columns, and one ``Relationship``
    per foreign key.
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
    """Taken from ``featuretools.entityset.relationship.Relationship``."""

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

    def _is_unique(self) -> bool:
        """True when this child has only one foreign key to this parent."""
        matches = [
            r
            for r in self.entityset.relationships
            if r._child_dataframe_name == self._child_dataframe_name
            and r._parent_dataframe_name == self._parent_dataframe_name
        ]
        return len(matches) == 1

    @property
    def parent_name(self) -> str:
        if self._is_unique():
            return self._parent_dataframe_name
        return "%s[%s]" % (self._parent_dataframe_name, self._child_column_name)

    @property
    def child_name(self) -> str:
        if self._is_unique():
            return self._child_dataframe_name
        return "%s[%s]" % (self._child_dataframe_name, self._child_column_name)

    def __repr__(self) -> str:
        return "<Relationship: %s.%s -> %s.%s>" % (
            self._child_dataframe_name,
            self._child_column_name,
            self._parent_dataframe_name,
            self._parent_column_name,
        )


class RelationshipPath:
    """Taken from ``featuretools.entityset.relationship.RelationshipPath``.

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
    """Taken from ``featuretools.feature_base.feature_base.FeatureBase``."""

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
    """Taken from ``featuretools.feature_base.IdentityFeature``. Depth 0."""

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
    """Taken from ``featuretools.feature_base.DirectFeature``.

    The relationship step is forward: the feature lives on the child and
    copies a feature from the parent. The name is ``parent.base``.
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
    """Taken from ``featuretools.feature_base.AggregationFeature``.

    The relationship step is backward: the feature lives on the parent and
    aggregates a feature from the child. A unique foreign key names the child
    table (``MEAN(orders.qty)``). A second foreign key to the same parent
    uses the Featuretools alias (``MEAN(orders[uid].qty)``).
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
        self._path_is_unique = _path_is_unique(relationship_path)
        super().__init__(
            parent_dataframe_name,
            [base_feature],
            relationship_path,
            primitive,
        )

    def relationship_path_name(self) -> str:
        if self._path_is_unique:
            return self.child_dataframe_name
        return self.relationship_path.name

    def generate_name(self) -> str:
        return self.primitive.generate_name(
            base_feature_names=[bf.get_name() for bf in self.base_features],
            relationship_path_name=self.relationship_path_name(),
            parent_dataframe_name=self.parent_dataframe_name,
            where_str="",
            use_prev_str="",
        )


def _path_is_unique(path: RelationshipPath) -> bool:
    """One backward edge whose child has a single foreign key to that parent."""
    if len(path) != 1:
        return False
    is_forward, relationship = path[0]
    if is_forward:
        return False
    return relationship._is_unique()
