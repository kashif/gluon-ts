# Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# or in the "license" file accompanying this file. This file is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

import heapq
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

from gluonts.core.component import equals, validated

NodeRef = Union[int, str]
T = TypeVar("T")
_UNSET: object = object()


class CausalDAG:
    """
    Specification of a temporal causal Directed Acyclic Graph (DAG) over
    ``K`` endogenous time-series variables.

    At each time step ``t``, the joint distribution factorizes according to
    a topological ordering of the contemporaneous DAG:

    .. math::

        p(X_t \\mid X_{<t}, C_{\\le t})
        = \\prod_{j \\in \\pi}
          p\\bigl(X_{t, j} \\mid h_{t, j}(X_{<t}, C_{\\le t}),\\,
          X_{t, \\mathrm{Pa}_G(j)}\\bigr),

    where ``adjacency[i][j] == 1`` encodes a contemporaneous causal edge
    :math:`X_{t, i} \\to X_{t, j}`.

    Optionally, ``lag_adjacency[i][j] == 1`` restricts which past variables
    :math:`X_{<t, i}` may causally influence :math:`X_{t, j}`. When
    ``lag_adjacency`` is ``None`` (the default), all past variables may
    influence every node at time ``t``.

    Parameters
    ----------
    adjacency
        Square ``K x K`` binary matrix (values in ``{0, 1}``) representing
        contemporaneous causal edges where ``adjacency[i][j] == 1`` means
        node ``i`` is a causal parent of node ``j`` at the same time step.
        Must be acyclic with zeros on the diagonal.
    node_names
        Optional list of ``K`` unique names for the nodes (e.g.,
        ``["control", "target"]`` or ``["price", "promo", "sales"]``).
    lag_adjacency
        Optional square ``K x K`` binary matrix where
        ``lag_adjacency[i][j] == 1`` means past values of node ``i``
        (:math:`X_{<t, i}`) can influence node ``j`` at time ``t``.
        Self-loops (``lag_adjacency[j][j] == 1``) are allowed and represent
        autoregressive dependence. If ``None``, all past variables are
        accessible to every node.
    """

    @validated()
    def __init__(
        self,
        adjacency: List[List[int]],
        node_names: Optional[List[str]] = None,
        lag_adjacency: Optional[List[List[int]]] = None,
    ) -> None:
        if not adjacency:
            raise ValueError("`adjacency` must be a non-empty square matrix.")

        num_nodes = len(adjacency)
        for row_idx, row in enumerate(adjacency):
            if len(row) != num_nodes:
                raise ValueError(
                    f"`adjacency` must be square ({num_nodes}x{num_nodes}), "
                    f"got row {row_idx} of length {len(row)}."
                )
            for col_idx, val in enumerate(row):
                if val not in (0, 1):
                    raise ValueError(
                        f"`adjacency` entries must be 0 or 1, "
                        f"got {val!r} at ({row_idx}, {col_idx})."
                    )
            if row[row_idx] != 0:
                raise ValueError(
                    f"Contemporaneous self-loop detected at node {row_idx}."
                )

        if node_names is not None:
            if len(node_names) != num_nodes:
                raise ValueError(
                    f"`node_names` length ({len(node_names)}) must match "
                    f"number of nodes ({num_nodes})."
                )
            if len(set(node_names)) != num_nodes:
                raise ValueError("`node_names` must contain unique strings.")

        if lag_adjacency is not None:
            if len(lag_adjacency) != num_nodes:
                raise ValueError(
                    f"`lag_adjacency` must have {num_nodes} rows, "
                    f"got {len(lag_adjacency)}."
                )
            for row_idx, row in enumerate(lag_adjacency):
                if len(row) != num_nodes:
                    raise ValueError(
                        f"`lag_adjacency` must be square "
                        f"({num_nodes}x{num_nodes}), "
                        f"got row {row_idx} of length {len(row)}."
                    )
                for col_idx, val in enumerate(row):
                    if val not in (0, 1):
                        raise ValueError(
                            f"`lag_adjacency` entries must be 0 or 1, "
                            f"got {val!r} at ({row_idx}, {col_idx})."
                        )

        self.adjacency = [[int(v) for v in row] for row in adjacency]
        self.node_names = list(node_names) if node_names is not None else None
        self.lag_adjacency = (
            [[int(v) for v in row] for row in lag_adjacency]
            if lag_adjacency is not None
            else None
        )
        self._num_nodes = num_nodes
        self._name_to_idx = (
            {name: idx for idx, name in enumerate(self.node_names)}
            if self.node_names is not None
            else {}
        )
        self._parents: List[List[int]] = [
            [i for i in range(num_nodes) if self.adjacency[i][j] == 1]
            for j in range(num_nodes)
        ]
        self._children: List[List[int]] = [
            [j for j in range(num_nodes) if self.adjacency[i][j] == 1]
            for i in range(num_nodes)
        ]
        self._topological_order = self._compute_topological_order()

    def _compute_topological_order(self) -> List[int]:
        in_degree = [len(self._parents[j]) for j in range(self._num_nodes)]
        heap = [j for j in range(self._num_nodes) if in_degree[j] == 0]
        heapq.heapify(heap)

        order: List[int] = []
        while heap:
            node = heapq.heappop(heap)
            order.append(node)
            for child in self._children[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    heapq.heappush(heap, child)

        if len(order) != self._num_nodes:
            raise ValueError(
                "Contemporaneous `adjacency` matrix contains a cycle and is "
                "not a valid DAG."
            )
        return order

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def topological_order(self) -> List[int]:
        return list(self._topological_order)

    @property
    def has_lag_constraints(self) -> bool:
        return self.lag_adjacency is not None

    def node_index(self, node: NodeRef) -> int:
        if isinstance(node, int):
            if not (0 <= node < self._num_nodes):
                raise IndexError(
                    f"Node index {node} out of range [0, {self._num_nodes})."
                )
            return node
        if isinstance(node, str):
            if node not in self._name_to_idx:
                raise KeyError(
                    f"Unknown node name {node!r}. "
                    f"Known node names: {self.node_names}."
                )
            return self._name_to_idx[node]
        raise TypeError(
            f"Node reference must be int or str, got {type(node).__name__}."
        )

    def node_name(self, index: int) -> str:
        idx = self.node_index(index)
        if self.node_names is not None:
            return self.node_names[idx]
        return f"node_{idx}"

    def parents(self, node: NodeRef) -> List[int]:
        return list(self._parents[self.node_index(node)])

    def children(self, node: NodeRef) -> List[int]:
        return list(self._children[self.node_index(node)])

    def lag_parents(self, node: NodeRef) -> List[int]:
        j = self.node_index(node)
        if self.lag_adjacency is None:
            return list(range(self._num_nodes))
        return [i for i in range(self._num_nodes) if self.lag_adjacency[i][j]]

    def ancestors(self, node: NodeRef) -> List[int]:
        visited = set()
        stack = list(self._parents[self.node_index(node)])
        while stack:
            curr = stack.pop()
            if curr not in visited:
                visited.add(curr)
                stack.extend(self._parents[curr])
        return sorted(visited)

    def descendants(self, node: NodeRef) -> List[int]:
        visited = set()
        stack = list(self._children[self.node_index(node)])
        while stack:
            curr = stack.pop()
            if curr not in visited:
                visited.add(curr)
                stack.extend(self._children[curr])
        return sorted(visited)

    def __eq__(self, other: object) -> bool:
        return equals(self, other)

    def resolve_per_node(
        self,
        value: Union[T, List[T], Dict[NodeRef, T]],
        name: str,
        default: Any = _UNSET,
    ) -> List[T]:
        """
        Resolve a per-node setting supplied as a single scalar value, a list
        of length ``num_nodes``, or a dictionary keyed by node index or node
        name into an ordered list of length ``num_nodes``.
        """
        if isinstance(value, list):
            if len(value) != self._num_nodes:
                raise ValueError(
                    f"`{name}` length ({len(value)}) must match "
                    f"dag.num_nodes ({self._num_nodes})."
                )
            return list(value)
        if isinstance(value, dict):
            resolved: List[Any] = [default] * self._num_nodes
            seen = set()
            for node_ref, item in value.items():
                idx = self.node_index(node_ref)
                if idx in seen:
                    raise ValueError(
                        f"Duplicate entry for node {idx} in `{name}`."
                    )
                seen.add(idx)
                resolved[idx] = item
            if default is _UNSET and len(seen) != self._num_nodes:
                missing = [
                    self.node_name(i)
                    for i in range(self._num_nodes)
                    if i not in seen
                ]
                raise ValueError(
                    f"`{name}` is missing entries for nodes: {missing}."
                )
            return resolved
        return [value for _ in range(self._num_nodes)]

    @classmethod
    def from_edges(
        cls,
        num_nodes: Optional[int] = None,
        edges: Iterable[Tuple[NodeRef, NodeRef]] = (),
        node_names: Optional[Sequence[str]] = None,
        lag_edges: Optional[Iterable[Tuple[NodeRef, NodeRef]]] = None,
    ) -> "CausalDAG":
        """
        Construct a ``CausalDAG`` from a list of directed edges ``(u, v)``
        meaning ``u -> v``.
        """
        names_list = list(node_names) if node_names is not None else None
        if num_nodes is None:
            if names_list is None:
                raise ValueError(
                    "Either `num_nodes` or `node_names` must be provided."
                )
            num_nodes = len(names_list)

        name_to_idx = (
            {name: idx for idx, name in enumerate(names_list)}
            if names_list is not None
            else {}
        )

        def _resolve(ref: NodeRef) -> int:
            if isinstance(ref, int):
                if not (0 <= ref < num_nodes):
                    raise IndexError(
                        f"Node index {ref} out of range [0, {num_nodes})."
                    )
                return ref
            if isinstance(ref, str) and ref in name_to_idx:
                return name_to_idx[ref]
            raise KeyError(
                f"Cannot resolve node reference {ref!r} "
                f"with node_names={names_list}."
            )

        adjacency = [[0] * num_nodes for _ in range(num_nodes)]
        for src, dst in edges:
            adjacency[_resolve(src)][_resolve(dst)] = 1

        lag_adjacency = None
        if lag_edges is not None:
            lag_adjacency = [[0] * num_nodes for _ in range(num_nodes)]
            for src, dst in lag_edges:
                lag_adjacency[_resolve(src)][_resolve(dst)] = 1

        return cls(
            adjacency=adjacency,
            node_names=names_list,
            lag_adjacency=lag_adjacency,
        )

    @classmethod
    def control_target(
        cls,
        control_name: str = "control",
        target_name: str = "target",
        lag_adjacency: Optional[List[List[int]]] = None,
    ) -> "CausalDAG":
        """
        Convenience constructor for a 2-node DAG: ``control -> target``.
        """
        return cls(
            adjacency=[[0, 1], [0, 0]],
            node_names=[control_name, target_name],
            lag_adjacency=lag_adjacency,
        )

    @classmethod
    def chain(
        cls,
        num_nodes: int,
        node_names: Optional[Sequence[str]] = None,
        lag_adjacency: Optional[List[List[int]]] = None,
    ) -> "CausalDAG":
        """
        Construct a chain DAG: ``0 -> 1 -> ... -> K - 1``.
        """
        if num_nodes < 1:
            raise ValueError("`num_nodes` must be >= 1.")
        edges = [(i, i + 1) for i in range(num_nodes - 1)]
        return (
            cls.from_edges(
                num_nodes=num_nodes,
                edges=edges,
                node_names=node_names,
                lag_edges=None,
            )
            if lag_adjacency is None
            else cls(
                adjacency=[
                    [1 if j == i + 1 else 0 for j in range(num_nodes)]
                    for i in range(num_nodes)
                ],
                node_names=list(node_names)
                if node_names is not None
                else None,
                lag_adjacency=lag_adjacency,
            )
        )

    @classmethod
    def independent(
        cls,
        num_nodes: int,
        node_names: Optional[Sequence[str]] = None,
        lag_adjacency: Optional[List[List[int]]] = None,
    ) -> "CausalDAG":
        """
        Construct a DAG with no contemporaneous edges (all nodes conditionally
        independent given the temporal history).
        """
        if num_nodes < 1:
            raise ValueError("`num_nodes` must be >= 1.")
        return cls(
            adjacency=[[0] * num_nodes for _ in range(num_nodes)],
            node_names=list(node_names) if node_names is not None else None,
            lag_adjacency=lag_adjacency,
        )
