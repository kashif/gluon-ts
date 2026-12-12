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

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Type, Union

import numpy as np

from gluonts.core.component import validated
from gluonts.dataset.common import DataEntry, Dataset
from gluonts.dataset.field_names import FieldName
from gluonts.transform import MapTransformation, SimpleTransformation

from .dag import CausalDAG, NodeRef

INTERVENTIONS_FIELD = "interventions"
FACTUAL_TARGET_FIELD = "factual_target"


class EnsureInterventions(MapTransformation):
    """
    Ensures every inference ``DataEntry`` contains an aligned
    ``interventions`` array of shape ``(num_nodes, T + lead_time + H)`` so
    that ``InstanceSplitter`` extracts ``future_interventions`` of shape
    ``(H, num_nodes)``.

    * If ``interventions`` is missing or ``None``, creates an all-``NaN``
      array (pure observational forecasting).
    * If ``interventions`` has shape ``(num_nodes, prediction_length)``,
      left-pads it with ``T + lead_time`` ``NaN`` columns.
    * If ``interventions`` already has length ``>= T + lead_time + H``,
      keeps it as-is for slicing by ``InstanceSplitter``.
    """

    @validated()
    def __init__(
        self,
        num_nodes: int,
        prediction_length: int,
        lead_time: int = 0,
        field: str = INTERVENTIONS_FIELD,
        target_field: str = FieldName.TARGET,
        dtype: Type = np.float32,
    ) -> None:
        self.num_nodes = num_nodes
        self.prediction_length = prediction_length
        self.lead_time = lead_time
        self.field = field
        self.target_field = target_field
        self.dtype = dtype

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        if is_train:
            return data

        history_len = np.asarray(data[self.target_field]).shape[-1]
        required_len = history_len + self.lead_time + self.prediction_length

        if self.field not in data or data[self.field] is None:
            data[self.field] = np.full(
                (self.num_nodes, required_len), np.nan, dtype=self.dtype
            )
            return data

        arr = np.asarray(data[self.field], dtype=self.dtype)
        if arr.ndim != 2 or arr.shape[0] != self.num_nodes:
            raise ValueError(
                f"Expected `{self.field}` to have shape "
                f"({self.num_nodes}, prediction_length) or "
                f"({self.num_nodes}, >= {required_len}), got {arr.shape}."
            )

        if arr.shape[1] == self.prediction_length:
            pad = np.full(
                (self.num_nodes, history_len + self.lead_time),
                np.nan,
                dtype=self.dtype,
            )
            data[self.field] = np.concatenate((pad, arr), axis=1)
        elif arr.shape[1] >= required_len:
            data[self.field] = arr
        else:
            raise ValueError(
                f"`{self.field}` time length ({arr.shape[1]}) must equal "
                f"`prediction_length` ({self.prediction_length}) or be >= "
                f"history_len + lead_time + prediction_length ({required_len})."
            )

        return data


class ApplyInterventions(SimpleTransformation):
    """
    Serializable GluonTS transformation that attaches Pearl ``do()``
    interventions to each ``DataEntry`` for interventional ("what-if")
    forecasting.

    Interventions can be chained: if an ``interventions`` field already
    exists on a ``DataEntry``, non-``NaN`` entries from this transform
    override the corresponding horizon entries while preserving existing
    interventions on other nodes/steps.

    Parameters
    ----------
    interventions
        Mapping from node index (``int``) or node name (``str``, requires
        ``dag``) to either a scalar constant (applied across the full
        ``prediction_length``) or a list of length ``prediction_length``
        (where ``float('nan')`` means "do not intervene at this step").
    prediction_length
        Forecast horizon length.
    dag
        Optional ``CausalDAG`` (required when addressing nodes by string name
        or when ``num_nodes`` is omitted).
    num_nodes
        Optional number of DAG nodes (inferred from ``dag`` if provided).
    field
        Field name under which interventions are stored.
    dtype
        NumPy dtype for the intervention array.
    """

    @validated()
    def __init__(
        self,
        interventions: Dict[NodeRef, Union[float, int, List[float]]],
        prediction_length: int,
        dag: Optional[CausalDAG] = None,
        num_nodes: Optional[int] = None,
        field: str = INTERVENTIONS_FIELD,
        dtype: Type = np.float32,
    ) -> None:
        if dag is not None:
            resolved_num_nodes = dag.num_nodes
            if num_nodes is not None and num_nodes != resolved_num_nodes:
                raise ValueError(
                    f"`num_nodes` ({num_nodes}) does not match "
                    f"`dag.num_nodes` ({resolved_num_nodes})."
                )
        elif num_nodes is not None:
            resolved_num_nodes = num_nodes
        else:
            raise ValueError("Either `dag` or `num_nodes` must be provided.")

        self.interventions = interventions
        self.prediction_length = prediction_length
        self.dag = dag
        self.num_nodes = resolved_num_nodes
        self.field = field
        self.dtype = dtype

        # Pre-validate and materialize the (K, H) intervention matrix
        matrix = np.full(
            (resolved_num_nodes, prediction_length), np.nan, dtype=dtype
        )
        for node_ref, values in interventions.items():
            if dag is not None:
                idx = dag.node_index(node_ref)
            else:
                if not isinstance(node_ref, int):
                    raise ValueError(
                        f"Node name {node_ref!r} requires `dag` to be provided."
                    )
                if not (0 <= node_ref < resolved_num_nodes):
                    raise IndexError(
                        f"Node index {node_ref} out of range "
                        f"[0, {resolved_num_nodes})."
                    )
                idx = node_ref

            if isinstance(values, (int, float, np.number)):
                matrix[idx, :] = float(values)
            else:
                arr = np.asarray(values, dtype=dtype)
                if arr.ndim != 1 or arr.shape[0] != prediction_length:
                    raise ValueError(
                        f"Intervention for node {node_ref!r} must be a scalar "
                        f"or 1D sequence of length {prediction_length}, "
                        f"got shape {arr.shape}."
                    )
                matrix[idx, :] = arr

        self._matrix = matrix

    def transform(self, data: DataEntry) -> DataEntry:
        if self.field not in data or data[self.field] is None:
            data[self.field] = self._matrix.copy()
            return data

        existing = np.asarray(data[self.field], dtype=self.dtype).copy()
        if existing.ndim != 2 or existing.shape[0] != self.num_nodes:
            raise ValueError(
                f"Existing `{self.field}` has incompatible shape "
                f"{existing.shape}; expected ({self.num_nodes}, >= "
                f"{self.prediction_length})."
            )
        if existing.shape[1] < self.prediction_length:
            raise ValueError(
                f"Existing `{self.field}` time length ({existing.shape[1]}) "
                f"is shorter than `prediction_length` "
                f"({self.prediction_length})."
            )

        mask = ~np.isnan(self._matrix)
        tail = existing[:, -self.prediction_length :]
        tail[mask] = self._matrix[mask]
        data[self.field] = existing
        return data


def do(
    dataset: Dataset,
    interventions: Dict[
        NodeRef, Union[float, int, Sequence[float], np.ndarray]
    ],
    prediction_length: int,
    dag: Optional[CausalDAG] = None,
    num_nodes: Optional[int] = None,
    field: str = INTERVENTIONS_FIELD,
) -> Dataset:
    """
    Apply Pearl's ``do()`` operator to a GluonTS dataset for interventional
    ("what-if") forecasting.

    Examples
    --------
    >>> data = [{"target": np.zeros((2, 10))}]
    >>> scenario = do(
    ...     data, {"control": [2.0, 3.0]}, prediction_length=2,
    ...     dag=CausalDAG.control_target(),
    ... )
    >>> next(iter(scenario))["interventions"].tolist()
    [[2.0, 3.0], [nan, nan]]

    Parameters
    ----------
    dataset
        Input GluonTS dataset.
    interventions
        Mapping from node index or node name (if ``dag`` is provided) to a
        scalar constant or a 1D array/sequence of length ``prediction_length``
        (with ``np.nan`` for steps left unintervened).
    prediction_length
        Forecast horizon length.
    dag
        Optional ``CausalDAG`` for resolving named nodes and ``num_nodes``.
    num_nodes
        Optional number of DAG nodes (inferred from ``dag`` if provided).
    field
        Field name for storing interventions (default: ``"interventions"``).

    Returns
    -------
    Dataset
        Lazily transformed GluonTS dataset ready for ``predictor.predict()``.
    """
    normalized: Dict[NodeRef, Union[float, int, List[float]]] = {}
    for node_ref, val in interventions.items():
        if isinstance(val, (int, float, np.number)):
            normalized[node_ref] = float(val)
        else:
            normalized[node_ref] = [float(x) for x in np.asarray(val).tolist()]

    transform = ApplyInterventions(
        interventions=normalized,
        prediction_length=prediction_length,
        dag=dag,
        num_nodes=num_nodes,
        field=field,
    )
    return transform.apply(dataset, is_train=False)


class ExtractFactualTarget(SimpleTransformation):
    """
    Splits the trailing ``prediction_length`` steps of a full multivariate
    ``target`` array of shape ``(K, T + lead_time + H)`` into:

    * ``target`` of shape ``(K, T)`` (past history), and
    * ``factual_target`` of shape ``(K, H)`` (realized factual horizon for
      Pearl Level-3 counterfactual abduction).

    If ``factual_target`` is already present on a ``DataEntry``, the entry is
    returned unchanged.
    """

    @validated()
    def __init__(
        self,
        prediction_length: int,
        lead_time: int = 0,
        target_field: str = FieldName.TARGET,
        output_field: str = FACTUAL_TARGET_FIELD,
        dtype: Type = np.float32,
    ) -> None:
        self.prediction_length = prediction_length
        self.lead_time = lead_time
        self.target_field = target_field
        self.output_field = output_field
        self.dtype = dtype

    def transform(self, data: DataEntry) -> DataEntry:
        if self.output_field in data and data[self.output_field] is not None:
            return data

        target = np.asarray(data[self.target_field], dtype=self.dtype)
        if target.ndim != 2:
            raise ValueError(
                f"Expected `{self.target_field}` to be 2D (K, T), "
                f"got shape {target.shape}."
            )
        tail_len = self.lead_time + self.prediction_length
        if target.shape[1] <= tail_len:
            raise ValueError(
                f"`{self.target_field}` length ({target.shape[1]}) must be "
                f"greater than lead_time + prediction_length ({tail_len})."
            )

        data[self.output_field] = target[:, -self.prediction_length :].copy()
        data[self.target_field] = target[:, :-tail_len].copy()
        return data


class _UnpackSplitPairs:
    """
    Lightweight iterable adapter that accepts either standard ``DataEntry``
    dicts or ``(input_entry, label_entry)`` tuples produced by
    ``gluonts.dataset.split.split(...).generate_instances(...)``.
    """

    def __init__(
        self,
        dataset: Union[Dataset, Iterable[Tuple[DataEntry, DataEntry]]],
        factual_field: str = FACTUAL_TARGET_FIELD,
        target_field: str = FieldName.TARGET,
    ) -> None:
        self._dataset = dataset
        self._factual_field = factual_field
        self._target_field = target_field

    def __iter__(self):
        for item in self._dataset:
            if isinstance(item, tuple) and len(item) == 2:
                inp, label = item
                entry = dict(inp)
                entry[self._factual_field] = np.asarray(
                    label[self._target_field], dtype=np.float32
                )
                yield entry
            else:
                yield item


def counterfactual(
    dataset: Union[Dataset, Iterable[Tuple[DataEntry, DataEntry]]],
    interventions: Optional[
        Dict[NodeRef, Union[float, int, Sequence[float], np.ndarray]]
    ],
    prediction_length: int,
    dag: Optional[CausalDAG] = None,
    num_nodes: Optional[int] = None,
    lead_time: int = 0,
    interventions_field: str = INTERVENTIONS_FIELD,
    factual_field: str = FACTUAL_TARGET_FIELD,
) -> Dataset:
    """
    Prepare a dataset for Pearl Level-3 counterfactual forecasting
    (**Abduction -> Action -> Prediction**) with ``CausalDAGEstimator``'s
    predictor.

    Accepts any of:

    * A GluonTS dataset of full series whose ``target`` has length
      ``T + lead_time + prediction_length`` (the trailing horizon is extracted
      as the factual outcome for abduction).
    * An iterable of ``(input_entry, label_entry)`` tuples from
      ``gluonts.dataset.split.split(...).generate_instances(...)``.
    * Entries that already include a ``factual_target`` array of shape
      ``(K, prediction_length)``.

    Examples
    --------
    >>> data = [{"target": np.array([[2, 3, 4], [8, 9, 10]])}]
    >>> scenario = counterfactual(
    ...     data, {"control": 1.0}, prediction_length=2,
    ...     dag=CausalDAG.control_target(),
    ... )
    >>> entry = next(iter(scenario))
    >>> entry["target"].tolist()
    [[2.0], [8.0]]
    >>> entry["factual_target"].tolist()
    [[3.0, 4.0], [9.0, 10.0]]
    """
    unpacked: Dataset = _UnpackSplitPairs(dataset, factual_field=factual_field)  # type: ignore[assignment]
    tx: SimpleTransformation = ExtractFactualTarget(
        prediction_length=prediction_length,
        lead_time=lead_time,
        output_field=factual_field,
    )
    prepared = tx.apply(unpacked, is_train=False)

    if interventions:
        return do(
            prepared,
            interventions=interventions,
            prediction_length=prediction_length,
            dag=dag,
            num_nodes=num_nodes,
            field=interventions_field,
        )
    return prepared


class StackCausalFields(SimpleTransformation):
    """
    Stacks separate 1D time-series fields (such as ``["control", "target"]``)
    into a single multivariate ``(K, T)`` ``target`` array compatible with
    ``CausalDAGEstimator``.

    If ``extract_future_interventions=True`` and any input field extends past
    the reference field's length ``T`` (containing ``NaN`` or ``do``-values
    in the horizon), the trailing ``[T:]`` slice is automatically extracted
    into the ``interventions`` field.

    Parameters
    ----------
    fields
        Ordered list of 1D field names corresponding to DAG nodes
        ``0 .. K - 1``.
    output_field
        Output multivariate target field (default: ``FieldName.TARGET``).
    interventions_field
        Output interventions field when future slices are present.
    extract_future_interventions
        Whether to extract values past the reference length into
        ``interventions_field``.
    reference_field
        Field whose length defines the history length ``T``. Defaults to
        ``fields[-1]`` (e.g. ``"target"``).
    dtype
        NumPy dtype for stacked arrays.
    """

    @validated()
    def __init__(
        self,
        fields: List[str],
        output_field: str = FieldName.TARGET,
        interventions_field: str = INTERVENTIONS_FIELD,
        extract_future_interventions: bool = True,
        reference_field: Optional[str] = None,
        dtype: Type = np.float32,
    ) -> None:
        if not fields:
            raise ValueError("`fields` must be a non-empty list.")
        self.fields = list(fields)
        self.output_field = output_field
        self.interventions_field = interventions_field
        self.extract_future_interventions = extract_future_interventions
        self.reference_field = (
            reference_field if reference_field is not None else fields[-1]
        )
        if self.reference_field not in self.fields:
            raise ValueError(
                f"`reference_field` ({self.reference_field!r}) must be one of "
                f"`fields` ({self.fields})."
            )
        self.dtype = dtype

    def transform(self, data: DataEntry) -> DataEntry:
        arrays = [np.asarray(data[f], dtype=self.dtype) for f in self.fields]
        for f, arr in zip(self.fields, arrays):
            if arr.ndim != 1:
                raise ValueError(
                    f"Expected field {f!r} to be 1D, got shape {arr.shape}."
                )

        ref_idx = self.fields.index(self.reference_field)
        ref_len = arrays[ref_idx].shape[0]
        for f, arr in zip(self.fields, arrays):
            if arr.shape[0] < ref_len:
                raise ValueError(
                    f"Field {f!r} length ({arr.shape[0]}) is shorter than "
                    f"reference field {self.reference_field!r} length "
                    f"({ref_len})."
                )

        stacked_past = np.stack([arr[:ref_len] for arr in arrays], axis=0)
        data[self.output_field] = stacked_past

        if self.extract_future_interventions:
            max_future = max(arr.shape[0] - ref_len for arr in arrays)
            if max_future > 0:
                interventions = np.full(
                    (len(self.fields), max_future), np.nan, dtype=self.dtype
                )
                for idx, arr in enumerate(arrays):
                    extra = arr.shape[0] - ref_len
                    if extra > 0:
                        interventions[idx, :extra] = arr[
                            ref_len : ref_len + extra
                        ]
                data[self.interventions_field] = interventions

        return data
