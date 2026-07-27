"""Composable runtime order engine and reusable exact dataset index."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import operator
import threading
from typing import Any, Callable

import numpy as np

from ._api import (
    MonotonicOrder,
    _argsort_path,
    _field_options,
    _field_words,
    _native_float_sort_into,
    _native_bottom_k_lex,
    _native_lexargsort_into,
    _native_minmax_lex,
    _native_minmax_scalar,
    _native_select_lex,
    _native_select_scalar,
    _native_try_select_scalar,
    _native_try_select_range_f64,
    apply_order,
    hilbert_argsort,
    hilbert_encode,
    morton_argsort,
    morton_encode,
    radix_bytes_argsort,
    radix_string_argsort,
)


KeyFunction = Callable[[Any], Any]


@dataclass(frozen=True)
class EncodedKeys:
    """Auditable result of mapping semantic values to an executable order."""

    codec: str
    order_name: str
    size: int
    words: tuple[np.ndarray, ...] = ()
    source: object | None = field(default=None, repr=False, compare=False)
    variable_width: bool = False
    exact: bool = True
    missing_count: int = 0
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def word_count(self) -> int:
        return len(self.words)

    @property
    def storage_bytes(self) -> int:
        return int(sum(word.nbytes for word in self.words))


@dataclass(frozen=True)
class OrderPlan:
    """Immutable explanation of one engine execution path."""

    operation: str
    kernel: str
    codec: str
    order_name: str
    size: int
    word_count: int
    exact: bool
    stable: bool
    missing_count: int
    output_bytes: int
    workspace_bytes: int
    reference_warmed: bool
    reason: str
    workspace_reused: bool = False
    runtime_capacity: int = 0
    reference_used: bool = False
    reference_hit: bool = False
    fallback_used: bool = False
    reference_hint: str = ""
    drift_score: float = 0.0
    drifted: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "operation": self.operation,
            "kernel": self.kernel,
            "codec": self.codec,
            "order_name": self.order_name,
            "size": self.size,
            "word_count": self.word_count,
            "exact": self.exact,
            "stable": self.stable,
            "missing_count": self.missing_count,
            "output_bytes": self.output_bytes,
            "workspace_bytes": self.workspace_bytes,
            "reference_warmed": self.reference_warmed,
            "reason": self.reason,
            "workspace_reused": self.workspace_reused,
            "runtime_capacity": self.runtime_capacity,
            "reference_used": self.reference_used,
            "reference_hit": self.reference_hit,
            "fallback_used": self.fallback_used,
            "reference_hint": self.reference_hint,
            "drift_score": self.drift_score,
            "drifted": self.drifted,
        }

    def __str__(self) -> str:
        status = "exact, stable" if self.exact else "lossy source codec, stable"
        return (f"{self.operation}: {self.codec} -> {self.kernel} "
                f"({status}; N={self.size}; words={self.word_count}; "
                f"workspace={self.workspace_bytes} bytes; "
                f"reused={self.workspace_reused}; reference_hit={self.reference_hit})")


@dataclass(frozen=True)
class ReferenceProfile:
    """Immutable O(K) fitted quantile profile used only for planning hints."""

    knots: np.ndarray = field(repr=False, compare=False)
    n_bins: int
    atom_threshold: float

    def atom(self, q: float) -> tuple[float, float] | None:
        probability = min(1.0, max(0.0, float(q)))
        center = min(self.n_bins, max(0, int(round(probability*self.n_bins))))
        pivot = float(self.knots[center])
        left = center
        right = center
        while left != 0 and self.knots[left-1] == self.knots[center]:
            left -= 1
        while right != self.n_bins and self.knots[right+1] == self.knots[center]:
            right += 1
        mass = (right-left)/self.n_bins
        return (pivot, mass) if mass >= self.atom_threshold else None

    def interval(self, q: float, radius: int = 2) -> tuple[float, float, float, float]:
        probability = min(1.0, max(0.0, float(q)))
        center = min(self.n_bins, max(0, int(round(probability*self.n_bins))))
        width = max(1, operator.index(radius))
        left = max(0, center-width)
        right = min(self.n_bins, center+width)
        return (float(self.knots[left]), float(self.knots[right]),
                left/self.n_bins, right/self.n_bins)


@dataclass(frozen=True)
class DriftReport:
    expected_before: float
    observed_before: float
    expected_mass: float
    observed_mass: float
    score: float
    drifted: bool


@dataclass(frozen=True)
class PlannerStats:
    reference_hits: int
    reference_misses: int
    consecutive_misses: int
    reference_disabled: bool
    drift_score: float = 0.0


class OrderCodec:
    """Interface for semantic values that can produce executable order keys."""

    name = "custom"

    def encode(self, keys: object, *, descending: object = False,
               nulls: object = "last") -> EncodedKeys:
        raise NotImplementedError


def _string_domain(values: np.ndarray) -> bool:
    if values.ndim != 1:
        return False
    if values.dtype.kind in "SU":
        return True
    if values.dtype.kind != "O":
        return False
    present = next((value for value in values if value is not None), None)
    return isinstance(present, (str, bytes, np.str_, np.bytes_))


def _codec_name(values: np.ndarray) -> str:
    if values.dtype == np.dtype(np.uint64):
        return "uint64"
    if values.dtype == np.dtype(np.int64):
        return "int64"
    if values.dtype == np.dtype(np.float64):
        return "float64-total-order"
    if values.dtype.kind == "M":
        return "datetime64"
    if values.dtype.kind == "m":
        return "timedelta64"
    if values.dtype.kind in "SU":
        return "unicode" if values.dtype.kind == "U" else "bytes"
    if values.dtype.kind == "O":
        present = next((value for value in values if value is not None), None)
        if isinstance(present, (str, np.str_)):
            return "unicode"
        if isinstance(present, (bytes, np.bytes_)):
            return "bytes"
        return "uuid128"
    return str(values.dtype)


class AutoOrderCodec(OrderCodec):
    """Built-in exact dispatcher for every currently supported key domain."""

    name = "auto"

    def _single(self, keys: object, *, descending: bool,
                nulls: str) -> EncodedKeys:
        values = np.asarray(keys)
        if values.ndim != 1:
            raise ValueError("keys must be one-dimensional")
        if _string_domain(values):
            missing = int(sum(value is None for value in values))
            return EncodedKeys(
                codec=_codec_name(values),
                order_name="lexicographic variable-width order",
                size=values.size,
                source=keys,
                variable_width=True,
                missing_count=missing,
                metadata={"descending": descending, "nulls": nulls},
            )
        words = tuple(_field_words(keys, descending=descending, nulls=nulls))
        missing = 0
        if values.dtype == np.dtype(np.float64):
            missing = int(np.count_nonzero(np.isnan(values)))
        elif values.dtype.kind in "Mm":
            missing = int(np.count_nonzero(np.isnat(values)))
        elif values.dtype.kind == "O":
            missing = int(sum(value is None for value in values))
        return EncodedKeys(
            codec=_codec_name(values),
            order_name="monotonic unsigned-word order",
            size=values.size,
            words=words,
            source=np.ascontiguousarray(values),
            missing_count=missing,
            metadata={"descending": descending, "nulls": nulls},
        )

    def encode(self, keys: object, *, descending: object = False,
               nulls: object = "last") -> EncodedKeys:
        if not _is_composite(keys):
            if not isinstance(descending, (bool, np.bool_)):
                raise TypeError("descending must be bool for a single key field")
            if not isinstance(nulls, str):
                raise TypeError("nulls must be a string for a single key field")
            return self._single(keys, descending=bool(descending), nulls=nulls)

        directions = _field_options(descending, len(keys), "descending")
        null_policies = _field_options(nulls, len(keys), "nulls")
        encoded_fields: list[EncodedKeys] = []
        for value, reverse, null_policy in zip(keys, directions, null_policies):
            if not isinstance(reverse, (bool, np.bool_)):
                raise TypeError("descending entries must be bool")
            if not isinstance(null_policy, str):
                raise TypeError("nulls entries must be strings")
            encoded = self._single(
                value, descending=bool(reverse), nulls=null_policy,
            )
            if encoded.variable_width:
                raise TypeError("variable-width fields are not yet supported in composites")
            encoded_fields.append(encoded)
        sizes = {encoded.size for encoded in encoded_fields}
        if len(sizes) != 1:
            raise ValueError("all composite key fields must have equal length")
        return EncodedKeys(
            codec="lexicographic[" + ",".join(value.codec for value in encoded_fields) + "]",
            order_name="stable lexicographic field order",
            size=encoded_fields[0].size,
            words=tuple(word for value in encoded_fields for word in value.words),
            missing_count=sum(value.missing_count for value in encoded_fields),
            metadata={"field_count": len(encoded_fields)},
        )


class MortonOrderCodec(OrderCodec):
    """Quantized Morton (Z-order) curve codec exposed through ``EncodedKeys``.

    Lossy by construction: coordinates are quantized onto a fixed-bit grid
    before spreading, so ``exact=False`` and the loss (bits, clipping) is
    reported in ``EncodedKeys.metadata`` rather than hidden.
    """

    name = "morton"

    def __init__(self, *, bounds: object, bits: int | None = None,
                clip: bool = False):
        self.bounds = bounds
        self.bits = bits
        self.clip = clip

    def encode(self, keys: object, *, descending: object = False,
               nulls: object = "last") -> EncodedKeys:
        if not isinstance(descending, (bool, np.bool_)):
            raise TypeError("descending must be bool for a Morton key field")
        encoding = morton_encode(keys, bounds=self.bounds, bits=self.bits, clip=self.clip)
        word = np.bitwise_not(encoding.keys) if descending else encoding.keys
        return EncodedKeys(
            codec=f"morton{encoding.dimensions}d",
            order_name="quantized Morton Z-order curve",
            size=int(encoding.keys.size),
            words=(np.ascontiguousarray(word),),
            source=keys,
            exact=False,
            metadata={
                "descending": bool(descending), "nulls": nulls,
                "bits": encoding.bits, "dimensions": encoding.dimensions,
                "clipped_coordinates": encoding.clipped_coordinates,
                "bounds": encoding.bounds,
            },
        )


class HilbertOrderCodec(OrderCodec):
    """Quantized 2D Hilbert curve codec exposed through ``EncodedKeys``.

    Lossy by construction, like :class:`MortonOrderCodec`: quantization loss
    and clipping are reported explicitly rather than assumed away.
    """

    name = "hilbert"

    def __init__(self, *, bounds: object, bits: int = 32, clip: bool = False):
        self.bounds = bounds
        self.bits = bits
        self.clip = clip

    def encode(self, keys: object, *, descending: object = False,
               nulls: object = "last") -> EncodedKeys:
        if not isinstance(descending, (bool, np.bool_)):
            raise TypeError("descending must be bool for a Hilbert key field")
        encoding = hilbert_encode(keys, bounds=self.bounds, bits=self.bits, clip=self.clip)
        word = np.bitwise_not(encoding.keys) if descending else encoding.keys
        return EncodedKeys(
            codec="hilbert2d",
            order_name="quantized Hilbert space-filling curve",
            size=int(encoding.keys.size),
            words=(np.ascontiguousarray(word),),
            source=keys,
            exact=False,
            metadata={
                "descending": bool(descending), "nulls": nulls,
                "bits": encoding.bits, "dimensions": encoding.dimensions,
                "clipped_coordinates": encoding.clipped_coordinates,
                "bounds": encoding.bounds,
            },
        )


@dataclass(frozen=True)
class RuntimeStats:
    """Current reusable-workspace ownership and growth counters."""

    index_capacity: int
    float_capacity: int
    workspace_bytes: int
    growth_events: int


class OrderRuntime:
    """Thread-safe owner of grow-only buffers used by native kernels."""

    def __init__(self) -> None:
        self._index_workspace = np.empty(0, dtype=np.uintp)
        self._float_workspace = np.empty(0, dtype=np.float64)
        self._growth_events = 0
        self._lock = threading.RLock()

    @staticmethod
    def _capacity(current: int, required: int) -> int:
        if current >= required:
            return current
        return max(required, 1024 if current == 0 else current*2)

    def _ensure_index(self, size: int) -> bool:
        reused = self._index_workspace.size >= size
        if not reused:
            capacity = self._capacity(self._index_workspace.size, size)
            self._index_workspace = np.empty(capacity, dtype=np.uintp)
            self._growth_events += 1
        return reused

    def _ensure_float(self, size: int) -> bool:
        reused = self._float_workspace.size >= size
        if not reused:
            capacity = self._capacity(self._float_workspace.size, size)
            self._float_workspace = np.empty(capacity, dtype=np.float64)
            self._growth_events += 1
        return reused

    @property
    def stats(self) -> RuntimeStats:
        with self._lock:
            return RuntimeStats(
                index_capacity=int(self._index_workspace.size),
                float_capacity=int(self._float_workspace.size),
                workspace_bytes=int(self._index_workspace.nbytes+
                                    self._float_workspace.nbytes),
                growth_events=self._growth_events,
            )

    def reserve(self, size: int, *, indices: bool = True,
                float64: bool = True) -> RuntimeStats:
        required = operator.index(size)
        if required < 0:
            raise ValueError("workspace size must be nonnegative")
        with self._lock:
            if indices:
                self._ensure_index(required)
            if float64:
                self._ensure_float(required)
            return self.stats

    def clear(self) -> None:
        with self._lock:
            self._index_workspace = np.empty(0, dtype=np.uintp)
            self._float_workspace = np.empty(0, dtype=np.float64)

    def __reduce__(self):
        # threading.RLock is unpicklable, so this already fails today, but
        # with a low-level "cannot pickle '_thread.RLock' object" error deep
        # in default attribute pickling. Fail with an intentional, clearer
        # message instead: the buffers are grow-only *scratch* space with no
        # meaningful content to preserve across processes (they would just
        # reallocate from empty on first use anyway), so there is nothing
        # worth serializing here even if the lock were excluded.
        raise TypeError(
            "OrderRuntime is a live reusable-workspace owner (holds a "
            "threading.RLock) and is not picklable; construct a fresh "
            "OrderRuntime() in the target process instead."
        )

    def argsort(self, words: tuple[np.ndarray, ...]) -> tuple[np.ndarray, bool, int]:
        if not words:
            raise ValueError("at least one encoded key word is required")
        size = words[0].size
        indices = np.empty(size, dtype=np.uintp)
        # Multiword keys reserve n_words*size so the two-level lexargsort
        # can bucket-group every word in the pooled workspace (grow-only,
        # so repeated calls pay nothing extra).
        workspace_size = size * len(words)
        with self._lock:
            reused = self._ensure_index(workspace_size)
            _native_lexargsort_into(
                list(words), indices, self._index_workspace[:workspace_size],
            )
            capacity = int(self._index_workspace.size)
        return indices, reused, capacity

    def select(self, words: tuple[np.ndarray, ...], rank: int) -> tuple[int, bool, int]:
        if not words:
            raise ValueError("at least one encoded key word is required")
        size = words[0].size
        with self._lock:
            reused = self._ensure_index(size)
            index = _native_select_lex(
                list(words), rank, self._index_workspace[:size],
            )
            capacity = int(self._index_workspace.size)
        return index, reused, capacity

    def select_scalar(self, keys: np.ndarray, rank: int,
                      descending: bool) -> tuple[int, bool, int]:
        size = keys.size
        with self._lock:
            reused = self._ensure_index(size)
            index = _native_select_scalar(
                keys, rank, descending, self._index_workspace[:size],
            )
            capacity = int(self._index_workspace.size)
        return index, reused, capacity

    def select_range_f64(self, keys: np.ndarray, lower: float, upper: float,
                         rank: int, descending: bool) -> tuple[int | None, int, int,
                                                               bool, int]:
        with self._lock:
            reused = self._ensure_index(keys.size)
            index, before, candidates = _native_try_select_range_f64(
                keys, lower, upper, rank, descending,
                self._index_workspace[:keys.size],
            )
            capacity = int(self._index_workspace.size)
        return index, before, candidates, reused, capacity

    def minmax(self, words: tuple[np.ndarray, ...]) -> tuple[int, int]:
        return _native_minmax_lex(list(words))

    def minmax_scalar(self, keys: np.ndarray, descending: bool) -> tuple[int, int]:
        return _native_minmax_scalar(keys, descending)

    def bottom_k(self, words: tuple[np.ndarray, ...],
                 k: int) -> tuple[np.ndarray, bool, int]:
        if not words:
            raise ValueError("at least one encoded key word is required")
        size = words[0].size
        count = operator.index(k)
        with self._lock:
            reused = self._ensure_index(size)
            indices = _native_bottom_k_lex(
                list(words), count, self._index_workspace[:size],
            )
            capacity = int(self._index_workspace.size)
        return indices, reused, capacity

    def sort_float(self, values: np.ndarray) -> tuple[np.ndarray, bool, int]:
        out = np.empty_like(values)
        if values.size == 0:
            with self._lock:
                return out, True, int(self._float_workspace.size)
        with self._lock:
            reused = self._ensure_float(values.size)
            _native_float_sort_into(
                values, out, self._float_workspace[:values.size],
            )
            capacity = int(self._float_workspace.size)
        return out, reused, capacity


def _normalize_keys(keys: object) -> object:
    """Accept a structured NumPy array or a dict of equal-length columns.

    Both are normalized to the engine's native composite representation (a
    tuple of one-dimensional field arrays, most-significant field first),
    so a caller need not manually unpack ``arr['field']`` for every field.
    """
    if isinstance(keys, dict):
        if not keys:
            raise ValueError("columnar keys dict must not be empty")
        return tuple(np.asarray(column) for column in keys.values())
    if isinstance(keys, np.ndarray) and keys.dtype.names is not None:
        return tuple(np.ascontiguousarray(keys[name]) for name in keys.dtype.names)
    return keys


def _is_composite(keys: object) -> bool:
    """Distinguish a tuple of fields from an ordinary tuple of scalar keys."""
    return (isinstance(keys, tuple) and bool(keys) and
            all(np.asarray(field).ndim == 1 for field in keys))


def _materialize(payload: object, key: KeyFunction) -> object:
    """Evaluate a key function once per item and preserve composite fields."""
    values = [key(value) for value in payload]  # type: ignore[union-attr]
    if values and isinstance(values[0], tuple):
        width = len(values[0])
        if any(not isinstance(value, tuple) or len(value) != width for value in values):
            raise TypeError("all composite keys must be tuples of equal length")
        return tuple(np.asarray([value[column] for value in values])
                     for column in range(width))
    return np.asarray(values)


def _key_size(keys: object) -> int:
    if _is_composite(keys):
        sizes = [np.asarray(field).size for field in keys]
        if len(set(sizes)) != 1:
            raise ValueError("all composite key fields must have equal length")
        return sizes[0]
    values = np.asarray(keys)
    if values.ndim == 0:
        raise ValueError("keys must have at least one dimension")
    # Most domains are one field per item (ndim == 1); a codec such as
    # MortonOrderCodec/HilbertOrderCodec instead takes one (N, dims) array of
    # point coordinates per item, so only axis 0 is the item count here. Each
    # codec still validates the shape it actually requires.
    return int(values.shape[0])


def _snapshot_keys(keys: object) -> object:
    """Detach retained index keys from mutable caller-owned containers."""
    if _is_composite(keys):
        return tuple(np.array(field, copy=True, order="C") for field in keys)
    return np.array(keys, copy=True, order="C")


def _gather_subset(payload: object, indices: np.ndarray, axis: int):
    """Gather trusted index subsets without requiring a full permutation."""
    if isinstance(payload, np.ndarray):
        if indices.dtype != np.intp:
            # np.take before NumPy 2.1 rejects unsigned index arrays ('safe'
            # casting). Kernel indices are uintp values < N <= INTP_MAX, so a
            # signed reinterpretation is exact and, on contiguous input
            # (every caller today), zero-copy.
            indices = (indices.view(np.intp)
                       if indices.dtype == np.uintp and indices.flags.c_contiguous
                       else indices.astype(np.intp))
        return np.take(payload, indices, axis=axis)
    if axis != 0:
        raise ValueError("axis is supported only for NumPy arrays")
    return [payload[int(index)] for index in indices]  # type: ignore[index]


def _gather_one(payload: object, index: int, axis: int):
    if isinstance(payload, np.ndarray):
        return np.take(payload, index, axis=axis)
    if axis != 0:
        raise ValueError("axis is supported only for NumPy arrays")
    return payload[index]  # type: ignore[index]


@dataclass(frozen=True)
class RunMetadata:
    """Equal-key run boundaries over the ascending stable permutation.

    ``boundaries`` has ``run_count+1`` entries: ``boundaries[i]`` is the
    ascending-order start offset of run ``i``, and ``boundaries[-1] == len``.
    """

    boundaries: np.ndarray

    @property
    def run_count(self) -> int:
        return int(self.boundaries.size-1)

    @property
    def sizes(self) -> np.ndarray:
        return np.diff(self.boundaries)

    @property
    def nbytes(self) -> int:
        return int(self.boundaries.nbytes)


_INDEX_LEVELS = ("permutation", "bidirectional", "runs", "aggregates")


@dataclass
class OrderIndex:
    """Reusable exact order state for one materialized key snapshot.

    The index retains a payload reference, copied materialized keys and a
    stable ascending permutation. This deliberately costs ``O(N)`` memory:
    unlike the compact reference model, it can answer exact repeated
    order-statistic queries.

    ``level`` records which optional state was built *eagerly* at
    construction time (see :meth:`Order.index`). Every operation remains
    available regardless of level: lazily-computed state is cached on first
    use either way, so ``level`` only controls up-front construction cost,
    never a feature's availability.
    """

    engine: "Order"
    payload: object
    keys: object
    permutation: np.ndarray
    plan: OrderPlan
    axis: int = 0
    nulls: object = "last"
    level: str = "permutation"
    _descending: np.ndarray | None = field(default=None, init=False, repr=False)
    _inverse: np.ndarray | None = field(default=None, init=False, repr=False)
    _runs: RunMetadata | None = field(default=None, init=False, repr=False)
    _sorted_values_cache: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.level not in _INDEX_LEVELS:
            raise ValueError(f"level must be one of {_INDEX_LEVELS}")

    def __len__(self) -> int:
        return int(self.permutation.size)

    def __reduce__(self):
        # OrderIndex.engine is the live Order that produced it, itself not
        # picklable (see Order.__reduce__); several operations here
        # (descending views, runs, between) call back into that engine, so
        # this cannot be serialized independently of it either.
        raise TypeError(
            "OrderIndex references a live Order engine and is not "
            "picklable; rebuild with engine.index(payload, ...) in the "
            "target process instead. Its exact numeric state (`.keys`, "
            "`.permutation`) are plain NumPy arrays and pickle fine on "
            "their own if you only need those."
        )

    @property
    def storage_bytes(self) -> int:
        key_bytes = (sum(np.asarray(value).nbytes for value in self.keys)
                     if _is_composite(self.keys) else np.asarray(self.keys).nbytes)
        optional_bytes = sum(
            0 if state is None else state.nbytes
            for state in (self._descending, self._inverse, self._runs,
                          self._sorted_values_cache)
        )
        return int(key_bytes + self.permutation.nbytes + optional_bytes)

    def ordered(self, *, descending: bool = False):
        """Gather the indexed payload in stable ascending or descending order."""
        permutation = self._descending_permutation() if descending else self.permutation
        return apply_order(self.payload, permutation, axis=self.axis)

    @property
    def inverse_permutation(self) -> np.ndarray:
        """Return ``Pi^{-1}``: for each payload position, its ascending rank."""
        if self._inverse is None:
            inverse = np.empty_like(self.permutation)
            inverse[self.permutation] = np.arange(len(self), dtype=self.permutation.dtype)
            self._inverse = inverse
        return self._inverse

    @property
    def runs(self) -> RunMetadata:
        """Return equal-key run boundaries over the ascending permutation."""
        if self._runs is None:
            self._runs = RunMetadata(boundaries=self._run_boundaries())
        return self._runs

    def _run_boundaries(self) -> np.ndarray:
        n = len(self)
        if n == 0:
            return np.zeros(1, dtype=np.intp)
        encoded = self.engine.encode(self.keys, nulls=self.nulls)
        if encoded.variable_width:
            sorted_values = np.asarray(self.keys)[self.permutation]
            changed = sorted_values[1:] != sorted_values[:-1]
        else:
            changed = np.zeros(n-1, dtype=bool)
            for word in encoded.words:
                sorted_word = word[self.permutation]
                changed |= sorted_word[1:] != sorted_word[:-1]
        boundaries = np.flatnonzero(changed)+1
        return np.concatenate(([0], boundaries, [n])).astype(np.intp)

    def _descending_permutation(self) -> np.ndarray:
        """Stable descending view built from the ascending permutation.

        Reversing the whole ascending permutation puts equal-key runs in the
        correct (largest-key-first) order but also reverses each run's
        internal order; re-reversing every run's slice restores each run's
        original relative input order, giving an exact stable descending
        permutation in O(N) without a second full radix sort.
        """
        if self._descending is None:
            n = len(self)
            reversed_permutation = self.permutation[::-1].copy()
            boundaries = self._run_boundaries()
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                run_length = int(end-start)
                if run_length < 2:
                    continue
                reversed_start = n-int(end)
                reversed_end = n-int(start)
                reversed_permutation[reversed_start:reversed_end] = (
                    reversed_permutation[reversed_start:reversed_end][::-1]
                )
            self._descending = reversed_permutation
        return self._descending

    def _sorted_values(self) -> np.ndarray:
        """Materialized keys gathered in ascending order, for range queries."""
        if _is_composite(self.keys) or np.asarray(self.keys).ndim != 1:
            raise TypeError("between() requires a single one-dimensional scalar key field")
        if self._sorted_values_cache is None:
            self._sorted_values_cache = np.asarray(self.keys)[self.permutation]
        return self._sorted_values_cache

    def between(self, lower: object, upper: object, *, inclusive: str = "both"):
        """Return the exact stable payload gather and count for ``[lower,upper]``.

        ``inclusive`` selects which endpoints are part of the range: ``"both"``
        (default), ``"lower"``, ``"upper"``, or ``"neither"``. Runs in
        ``O(log N + M)`` for ``M`` matches, reusing the retained sorted keys.
        """
        if inclusive not in {"both", "lower", "upper", "neither"}:
            raise ValueError("inclusive must be 'both', 'lower', 'upper', or 'neither'")
        sorted_values = self._sorted_values()
        if lower > upper:
            lower, upper = upper, lower
        left_side = "left" if inclusive in ("both", "lower") else "right"
        right_side = "right" if inclusive in ("both", "upper") else "left"
        left = int(np.searchsorted(sorted_values, lower, side=left_side))
        right = int(np.searchsorted(sorted_values, upper, side=right_side))
        right = max(right, left)
        indices = self.permutation[left:right]
        return _gather_subset(self.payload, indices, self.axis), right-left

    def unique(self):
        """Return the distinct key values in ascending order (exact).

        Requires a single scalar key field (like :meth:`between`); use
        :attr:`runs` directly for labelled duplicate handling on composite
        keys.
        """
        return self._sorted_values()[self.runs.boundaries[:-1]].copy()

    def _single_clean_word(self, keys: object, operation: str) -> np.ndarray:
        """Encode keys and require one exact word with no missing values."""
        encoded = self.engine.encode(keys, nulls=self.nulls)
        if (encoded.variable_width or encoded.word_count != 1 or
                encoded.missing_count != 0):
            raise TypeError(
                f"{operation} supports single-word exact keys without "
                "missing values (int64/uint64/finite float64/datetime); "
                "rebuild with engine.index(...) for composite, string or "
                "missing-bearing keys"
            )
        return encoded.words[0]

    def _derived_plan(self, kernel: str, size: int, reason: str) -> OrderPlan:
        plan = replace(
            self.plan, operation="index", kernel=kernel, size=size,
            output_bytes=size*np.dtype(np.uintp).itemsize,
            workspace_bytes=0, reason=reason,
        )
        self.engine._publish_plan(plan)
        return plan

    @staticmethod
    def _concatenate_payload(left: object, right: object, axis: int):
        if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
            return np.concatenate([left, right], axis=axis)
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            raise TypeError(
                "merged_with requires both payloads to be NumPy arrays or "
                "both to be plain sequences"
            )
        return list(left) + list(right)

    def merged_with(self, delta: object, *, keys: object | None = None,
                    key: KeyFunction | None = None) -> "OrderIndex":
        """Return a new exact index over this snapshot's payload plus ``delta``.

        The delta is stable-argsorted alone (``O(D)``) and merged into the
        retained order by position arithmetic (``O(N + D)``) — no radix
        passes rerun over the original ``N`` elements. Neither this index
        nor its payload is mutated; the result is an independent snapshot
        whose permutation is bit-identical to a full rebuild of the
        concatenated payload. Equal keys keep original elements first
        (their payload positions precede the delta's), preserving
        stability exactly.
        """
        engine = self.engine
        delta_keys = engine._resolve_keys(delta, keys, key)
        delta_size = _key_size(delta_keys)
        if delta_size != Order._payload_size(delta, self.axis):
            raise ValueError("payload length and key length differ")
        old_word = self._single_clean_word(self.keys, "merged_with")
        retained_delta = _snapshot_keys(delta_keys)
        new_word = self._single_clean_word(retained_delta, "merged_with")
        size = len(self)
        if delta_size == 0:
            plan = self._derived_plan(
                "sorted-merge-index", size,
                "empty delta: retained permutation reused verbatim")
            return OrderIndex(engine, self.payload, self.keys,
                              self.permutation.copy(), plan,
                              axis=self.axis, nulls=self.nulls,
                              level="permutation")
        delta_permutation, _ = engine._argsort_core(
            retained_delta, nulls=self.nulls, need_plan=False)
        # Sorted keys come from the index's sorted-values cache (built once,
        # then reused by every subsequent merge/between) and are re-encoded
        # sequentially — much cheaper than the O(N) random gather
        # word[permutation], which is what made a naive merge lose to the
        # two-level rebuild it is supposed to beat.
        old_sorted_values = self._sorted_values()
        old_sorted = self._single_clean_word(old_sorted_values, "merged_with")
        new_sorted_values = np.asarray(retained_delta)[delta_permutation]
        new_sorted = new_word[delta_permutation]
        old_positions = (np.arange(size, dtype=np.intp)
                         + np.searchsorted(new_sorted, old_sorted, side="left"))
        new_positions = (np.arange(delta_size, dtype=np.intp)
                         + np.searchsorted(old_sorted, new_sorted, side="right"))
        merged = np.empty(size + delta_size, dtype=self.permutation.dtype)
        merged[old_positions] = self.permutation
        merged[new_positions] = delta_permutation + self.permutation.dtype.type(size)
        payload = self._concatenate_payload(self.payload, delta, self.axis)
        merged_keys = np.concatenate([np.asarray(self.keys),
                                      np.asarray(retained_delta)])
        plan = self._derived_plan(
            "sorted-merge-index", size + delta_size,
            f"stable merge of {size} retained + {delta_size} delta keys "
            "via two searchsorted position passes; O(N + D)")
        result = OrderIndex(engine, payload, merged_keys, merged, plan,
                            axis=self.axis, nulls=self.nulls,
                            level="permutation")
        # Hand the result its own sorted-values cache for free (both parts
        # are already sorted; the position scatters are near-sequential),
        # so chained incremental merges never pay the initial gather again.
        merged_sorted = np.empty(size + delta_size,
                                 dtype=np.asarray(old_sorted_values).dtype)
        merged_sorted[old_positions] = old_sorted_values
        merged_sorted[new_positions] = new_sorted_values
        result._sorted_values_cache = merged_sorted
        return result

    def refresh(self, payload: object | None = None, *,
                keys: object | None = None,
                key: KeyFunction | None = None) -> "OrderIndex":
        """Return a fresh exact index, reusing this permutation when valid.

        Revalidates the retained permutation against the (possibly
        modified) payload's keys in one ``O(N)`` pass using the full
        stability rule — accepted only if every adjacent pair is strictly
        increasing, or equal with ascending payload positions. A stable
        order is unique, so a passing permutation IS the exact answer; any
        failure (including a stale tie order that a plain sortedness check
        would miss) falls back to a full rebuild. Size changes always
        rebuild.
        """
        engine = self.engine
        target = self.payload if payload is None else payload
        materialized = engine._resolve_keys(target, keys, key)
        try:
            word = self._single_clean_word(materialized, "refresh")
        except TypeError:
            return engine.index(target, keys=materialized,
                                nulls=self.nulls, axis=self.axis)
        if word.size == len(self):
            ordered = word[self.permutation]
            strictly_less = ordered[:-1] < ordered[1:]
            stable_ties = ((ordered[:-1] == ordered[1:])
                           & (self.permutation[:-1] < self.permutation[1:]))
            if bool(np.all(strictly_less | stable_ties)):
                plan = self._derived_plan(
                    "revalidated-permutation", word.size,
                    "retained permutation revalidated in O(N) incl. the "
                    "stability tie rule; reused without re-sorting")
                return OrderIndex(engine, target, _snapshot_keys(materialized),
                                  self.permutation.copy(), plan,
                                  axis=self.axis, nulls=self.nulls,
                                  level="permutation")
        return engine.index(target, keys=materialized,
                            nulls=self.nulls, axis=self.axis)

    def select(self, rank: int):
        """Return one exact zero-based order statistic."""
        size = len(self)
        index = operator.index(rank)
        if index < 0:
            index += size
        if index < 0 or index >= size:
            raise IndexError("order-statistic rank is out of range")
        source_index = int(self.permutation[index])
        if isinstance(self.payload, np.ndarray):
            return np.take(self.payload, source_index, axis=self.axis)
        if self.axis != 0:
            raise ValueError("axis is supported only for NumPy arrays")
        return self.payload[source_index]  # type: ignore[index]

    @property
    def minimum(self):
        if not len(self):
            raise ValueError("minimum of an empty index")
        return self.select(0)

    @property
    def maximum(self):
        if not len(self):
            raise ValueError("maximum of an empty index")
        return self.select(-1)

    def median(self, *, method: str = "lower"):
        """Return an exact payload order statistic without numeric interpolation."""
        if not len(self):
            raise ValueError("median of an empty index")
        if method == "lower":
            rank = (len(self)-1)//2
        elif method == "higher":
            rank = len(self)//2
        else:
            raise ValueError("method must be 'lower' or 'higher'")
        return self.select(rank)

    def bottom_k(self, k: int):
        count = max(0, min(operator.index(k), len(self)))
        return _gather_subset(self.payload, self.permutation[:count], self.axis)

    def top_k(self, k: int):
        count = max(0, min(operator.index(k), len(self)))
        permutation = self._descending_permutation()[:count]
        return _gather_subset(self.payload, permutation, self.axis)


class Order:
    """Runtime engine for semantic keys, stable permutations and exact indexes.

    ``reference`` optionally warms a compact distribution model immediately.
    That model informs reference rank/quantile queries; exact ordering remains
    guaranteed by monotonic codecs and the native stable radix kernels.
    """

    def __init__(self, reference: object | None = None, *, key: KeyFunction | None = None,
                 codec: OrderCodec | None = None, runtime: OrderRuntime | None = None,
                 n_bins: int = 256, fitted_atom_threshold: float = 0.02,
                 fitted_interval_radius: int = 2, fitted_miss_limit: int = 3,
                 persistent_drift_limit: float = 0.25, drift_ewma_alpha: float = 0.2,
                 record_plan: bool = True):
        self.key = key
        self.record_plan = bool(record_plan)
        self.codec = AutoOrderCodec() if codec is None else codec
        if not isinstance(self.codec, OrderCodec):
            raise TypeError("codec must implement OrderCodec")
        self.runtime = OrderRuntime() if runtime is None else runtime
        if not isinstance(self.runtime, OrderRuntime):
            raise TypeError("runtime must be an OrderRuntime")
        self._owns_runtime = runtime is None
        self._last_plan: OrderPlan | None = None
        self.n_bins = operator.index(n_bins)
        if self.n_bins < 2:
            raise ValueError("n_bins must be at least 2")
        self.fitted_atom_threshold = float(fitted_atom_threshold)
        if not 0.0 <= self.fitted_atom_threshold <= 1.0:
            raise ValueError("fitted_atom_threshold must lie in [0,1]")
        self.fitted_interval_radius = operator.index(fitted_interval_radius)
        self.fitted_miss_limit = operator.index(fitted_miss_limit)
        if self.fitted_interval_radius < 1:
            raise ValueError("fitted_interval_radius must be positive")
        if self.fitted_miss_limit < 1:
            raise ValueError("fitted_miss_limit must be positive")
        self.persistent_drift_limit = float(persistent_drift_limit)
        if not 0.0 <= self.persistent_drift_limit <= 1.0:
            raise ValueError("persistent_drift_limit must lie in [0,1]")
        self.drift_ewma_alpha = float(drift_ewma_alpha)
        if not 0.0 < self.drift_ewma_alpha <= 1.0:
            raise ValueError("drift_ewma_alpha must lie in (0,1]")
        self._reference_hits = 0
        self._reference_misses = 0
        self._reference_consecutive_misses = 0
        self._reference_disabled = False
        self._drift_ewma = 0.0
        self.model: MonotonicOrder | None = None
        self.reference_profile: ReferenceProfile | None = None
        if reference is not None:
            reference_keys = _materialize(reference, key) if key is not None else reference
            if isinstance(reference_keys, tuple):
                raise TypeError("reference distribution requires one scalar numeric key")
            self.model = MonotonicOrder(reference_keys, n_bins=self.n_bins)
            self.model._engine = self
            knots = np.fromiter(
                (self.model.quantile(index/self.n_bins)
                 for index in range(self.n_bins+1)),
                dtype=np.float64,
                count=self.n_bins+1,
            )
            knots.setflags(write=False)
            self.reference_profile = ReferenceProfile(
                knots=knots,
                n_bins=self.n_bins,
                atom_threshold=self.fitted_atom_threshold,
            )

    @classmethod
    def fit(cls, reference: object, *, key: KeyFunction | None = None,
            codec: OrderCodec | None = None, runtime: OrderRuntime | None = None,
            n_bins: int = 256, fitted_atom_threshold: float = 0.02,
            fitted_interval_radius: int = 2, fitted_miss_limit: int = 3,
            persistent_drift_limit: float = 0.25, drift_ewma_alpha: float = 0.2,
            record_plan: bool = True) -> "Order":
        """Construct and statistically warm an engine in one operation."""
        return cls(reference, key=key, codec=codec, runtime=runtime, n_bins=n_bins,
                   fitted_atom_threshold=fitted_atom_threshold,
                   fitted_interval_radius=fitted_interval_radius,
                   fitted_miss_limit=fitted_miss_limit,
                   persistent_drift_limit=persistent_drift_limit,
                   drift_ewma_alpha=drift_ewma_alpha, record_plan=record_plan)

    @property
    def warmed(self) -> bool:
        return self.model is not None

    def close(self) -> None:
        if self.model is not None:
            self.model.close()
            self.model = None
            self.reference_profile = None
        if self._owns_runtime:
            self.runtime.clear()

    def reserve(self, size: int, *, indices: bool = True,
                float64: bool = True) -> RuntimeStats:
        """Preallocate native workspace so measured calls do not grow it."""
        return self.runtime.reserve(size, indices=indices, float64=float64)

    def clear_workspace(self) -> None:
        """Release reusable buffers while keeping the engine configuration."""
        self.runtime.clear()

    @property
    def planner_stats(self) -> PlannerStats:
        return PlannerStats(
            reference_hits=self._reference_hits,
            reference_misses=self._reference_misses,
            consecutive_misses=self._reference_consecutive_misses,
            reference_disabled=self._reference_disabled,
            drift_score=self._drift_ewma,
        )

    def reset_planner(self) -> None:
        self._reference_consecutive_misses = 0
        self._reference_disabled = False
        self._drift_ewma = 0.0

    def _record_reference(self, hit: bool, drift: float = 0.0) -> None:
        """Record one fitted-probe outcome and update the persistent drift score.

        ``drift`` is a per-call drift magnitude in ``[0,1]`` (0 = the
        reference distribution predicted this call exactly). It feeds an
        exponential moving average (``drift_ewma_alpha``) that persists
        across calls, so a planner that never strings together
        ``fitted_miss_limit`` *consecutive* misses but is nonetheless
        consistently, mildly wrong (a slowly drifting or oscillating
        distribution) is still eventually disabled, matching the epic's
        "beyond individual probes" requirement.
        """
        if hit:
            self._reference_hits += 1
            self._reference_consecutive_misses = 0
        else:
            self._reference_misses += 1
            self._reference_consecutive_misses += 1
        self._drift_ewma = (self.drift_ewma_alpha*min(1.0, max(0.0, drift))+
                            (1.0-self.drift_ewma_alpha)*self._drift_ewma)
        if (self._reference_consecutive_misses >= self.fitted_miss_limit or
                self._drift_ewma > self.persistent_drift_limit):
            self._reference_disabled = True

    def __enter__(self) -> "Order":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __reduce__(self):
        # Order can hold a native-handled MonotonicOrder (once warmed) and
        # an OrderRuntime (unpicklable, see OrderRuntime.__reduce__); `key`
        # may also be an arbitrary user callable such as a lambda, which is
        # commonly unpicklable too. Refuse explicitly and consistently
        # rather than let the failure mode depend on which of those happen
        # to be set on a given instance.
        raise TypeError(
            "Order is a live runtime engine (native workspace and, once "
            "warmed, a native reference model) and is not picklable; "
            "construct a fresh Order(...)/Order.fit(...) in the target "
            "process instead. Its OrderPlan/EncodedKeys results (from "
            "`explain()`/`encode()`/`last_plan`) are plain value objects "
            "and pickle fine on their own."
        )

    def rank(self, value: float) -> float:
        if self.model is None:
            raise RuntimeError("Order has no reference model; use Order.fit(reference)")
        return self.model.rank(value)

    def quantile(self, q: float) -> float:
        if self.model is None:
            raise RuntimeError("Order has no reference model; use Order.fit(reference)")
        return self.model.quantile(q)

    @property
    def last_plan(self) -> OrderPlan | None:
        """Return the most recent successfully executed plan, if any."""
        return self._last_plan

    def encode(self, keys: object, *, descending: object = False,
               nulls: object = "last") -> EncodedKeys:
        """Compile semantic keys into an auditable executable representation.

        ``keys`` may be a structured NumPy array or a dict of equal-length
        columns as well as the native scalar array / tuple-of-fields forms;
        both are normalized to one composite key before dispatch.
        """
        return self.codec.encode(_normalize_keys(keys), descending=descending, nulls=nulls)

    def _fused_scalar_encoding(self, keys: object, *, descending: object,
                               nulls: object) -> EncodedKeys | None:
        """Describe built-in scalar keys without materializing transformed words."""
        if not isinstance(self.codec, AutoOrderCodec) or _is_composite(keys):
            return None
        if not isinstance(descending, (bool, np.bool_)):
            raise TypeError("descending must be bool for a single key field")
        if not isinstance(nulls, str) or nulls not in {"first", "last", "error"}:
            raise ValueError("nulls must be 'first', 'last', or 'error'")
        values = np.asarray(keys)
        if values.ndim != 1 or values.dtype not in (
                np.dtype(np.uint64), np.dtype(np.int64)):
            return None
        return EncodedKeys(
            codec=_codec_name(values),
            order_name="fused monotonic scalar order",
            size=values.size,
            source=np.ascontiguousarray(values),
            metadata={"descending": bool(descending), "nulls": nulls},
        )

    def _try_fitted_atom(self, keys: object, rank: int, *, descending: object,
                         nulls: object) -> tuple[int | None, str, bool]:
        profile = self.reference_profile
        if (profile is None or self._reference_disabled or
                not isinstance(self.codec, AutoOrderCodec) or
                _is_composite(keys) or nulls != "last" or
                not isinstance(descending, (bool, np.bool_))):
            return None, "", False
        values = np.asarray(keys)
        if values.ndim != 1 or values.dtype not in (
                np.dtype(np.uint64), np.dtype(np.int64), np.dtype(np.float64)):
            return None, "", False
        q = 0.0 if values.size < 2 else rank/(values.size-1)
        natural_q = 1.0-q if bool(descending) else q
        atom = profile.atom(natural_q)
        if atom is None:
            return None, "", False
        pivot, mass = atom
        if values.dtype in (np.dtype(np.uint64), np.dtype(np.int64)):
            if not np.isfinite(pivot) or float(int(pivot)) != pivot:
                return None, "", False
            converted_pivot: object = int(pivot)
        else:
            converted_pivot = pivot
        selected = _native_try_select_scalar(
            np.ascontiguousarray(values), converted_pivot, rank, bool(descending),
        )
        hint = f"fitted atom pivot={pivot!r}, estimated_mass={mass:.6f}"
        return selected, hint, True

    def _try_fitted_interval(self, keys: object, rank: int, *, descending: object,
                             nulls: object) -> tuple[int | None, str, bool,
                                                     DriftReport | None, bool, int]:
        profile = self.reference_profile
        values = np.asarray(keys)
        if (profile is None or self._reference_disabled or
                not isinstance(self.codec, AutoOrderCodec) or _is_composite(keys) or
                nulls != "last" or not isinstance(descending, (bool, np.bool_)) or
                values.ndim != 1 or values.dtype != np.dtype(np.float64)):
            return None, "", False, None, False, 0
        q = 0.0 if values.size < 2 else rank/(values.size-1)
        natural_q = 1.0-q if bool(descending) else q
        lower, upper, lower_q, upper_q = profile.interval(
            natural_q, self.fitted_interval_radius,
        )
        if not np.isfinite(lower) or not np.isfinite(upper) or not lower < upper:
            return None, "", False, None, False, 0
        selected, before, candidates, reused, capacity = self.runtime.select_range_f64(
            np.ascontiguousarray(values), lower, upper, rank, bool(descending),
        )
        expected_before = 1.0-upper_q if bool(descending) else lower_q
        expected_mass = upper_q-lower_q
        observed_before = before/values.size
        observed_mass = candidates/values.size
        score = abs(observed_before-expected_before)+abs(observed_mass-expected_mass)
        report = DriftReport(
            expected_before=expected_before,
            observed_before=observed_before,
            expected_mass=expected_mass,
            observed_mass=observed_mass,
            score=score,
            drifted=selected is None or score > 0.10,
        )
        hint = (f"fitted interval=[{lower!r},{upper!r}], "
                f"expected_mass={expected_mass:.6f}, observed_mass={observed_mass:.6f}")
        return selected, hint, True, report, reused, capacity

    def _plan(self, encoded: EncodedKeys, operation: str) -> OrderPlan:
        index_bytes = encoded.size*np.dtype(np.uintp).itemsize
        if encoded.size == 0:
            kernel = "identity-empty"
            reason = "empty input needs no native passes"
            workspace = 0
        elif encoded.variable_width:
            kernel = "native-msd-bytes"
            reason = "variable-width lexicographic keys require byte-segment radix"
            workspace = index_bytes
        elif encoded.word_count == 1:
            path = _argsort_path(encoded.size)
            if path == 2:
                kernel = "native-two-level-argsort"
                reason = ("one monotonic uint64 word uses a stable MSD partition "
                          "plus short per-bucket LSD passes (cache-aware path)")
            elif path == 1:
                kernel = "native-parallel-lsd-u64"
                reason = "one monotonic uint64 word uses OpenMP-parallel stable radix passes"
            else:
                kernel = "native-lsd-u64"
                reason = "one monotonic uint64 word uses five stable radix passes"
            workspace = index_bytes
        else:
            kernel = "native-lsd-multiword"
            reason = (f"{encoded.word_count} most-significant-first words require "
                      "stable lexicographic radix composition")
            workspace = index_bytes
        return OrderPlan(
            operation=operation,
            kernel=kernel,
            codec=encoded.codec,
            order_name=encoded.order_name,
            size=encoded.size,
            word_count=encoded.word_count,
            exact=encoded.exact,
            stable=True,
            missing_count=encoded.missing_count,
            output_bytes=index_bytes,
            workspace_bytes=workspace,
            reference_warmed=self.warmed,
            reason=reason,
        )

    def _direct_float_plan(self, values: np.ndarray) -> OrderPlan:
        size_bytes = values.size*values.dtype.itemsize
        return OrderPlan(
            operation="sort",
            kernel="native-direct-float64-radix",
            codec="float64-total-order",
            order_name="IEEE-754 numeric total order with NaNs last",
            size=values.size,
            word_count=1,
            exact=True,
            stable=True,
            missing_count=int(np.count_nonzero(np.isnan(values))),
            output_bytes=size_bytes,
            workspace_bytes=size_bytes,
            reference_warmed=self.warmed,
            reason="direct value kernel preserves payloads and exact fast paths",
        )

    def explain(self, keys: object, *, operation: str = "argsort",
                descending: object = False, nulls: object = "last") -> OrderPlan:
        """Compile and explain a path without executing its native permutation."""
        if operation not in {"argsort", "sort", "index", "select", "minmax"}:
            raise ValueError(
                "operation must be 'argsort', 'sort', 'index', 'select', or 'minmax'"
            )
        if (operation == "sort" and isinstance(keys, np.ndarray) and
                keys.ndim == 1 and keys.dtype == np.dtype(np.float64) and
                isinstance(descending, (bool, np.bool_)) and nulls == "last"):
            return self._direct_float_plan(keys)
        encoded = (self._fused_scalar_encoding(
            keys, descending=descending, nulls=nulls,
        ) if operation in {"select", "minmax"} else None)
        if encoded is None:
            encoded = self.encode(keys, descending=descending, nulls=nulls)
        plan = self._plan(encoded, operation)
        if encoded.word_count == 0 and operation == "select":
            return replace(
                plan, kernel="native-fused-msd-radix-select", output_bytes=0,
                reason="codec transform is fused into stable MSD filtering",
            )
        if encoded.word_count == 0 and operation == "minmax":
            return replace(
                plan, kernel="native-fused-scalar-minmax", workspace_bytes=0,
                output_bytes=2*np.dtype(np.uintp).itemsize,
                reason="codec transform and endpoint scan execute in one native pass",
            )
        return plan

    def _publish_plan(self, plan: OrderPlan) -> None:
        """Record ``plan`` as ``last_plan``, unless telemetry is disabled.

        With ``record_plan=False`` this is the one place that skips paying
        for the finished :class:`OrderPlan` becoming visible to the caller;
        it does not skip *building* a plan that another method still needs
        to chain from (see :meth:`_argsort_core`).
        """
        self._last_plan = plan if self.record_plan else None

    def _argsort_core(self, keys: object, *, descending: object = False,
                      nulls: object = "last",
                      need_plan: bool = True) -> tuple[np.ndarray, OrderPlan | None]:
        """Compute the permutation and, unless ``need_plan`` is False, its plan.

        Callers that need to chain a derived plan (``index``, ``sort``) pass
        ``need_plan=True`` explicitly and use this directly, so their result
        never depends on whether *this* call's own plan would be published.
        Standalone ``argsort`` passes ``need_plan=self.record_plan``: on the
        smallest inputs, building an :class:`OrderPlan` is a measurable
        fraction of total call cost (dataclass construction, not native
        work), so a caller that only wants the permutation and has disabled
        telemetry skips it entirely rather than building and discarding it.
        """
        encoded = self.encode(keys, descending=descending, nulls=nulls)
        if encoded.variable_width:
            permutation = radix_string_argsort(
                encoded.source,
                descending=bool(encoded.metadata["descending"]),
                nulls=str(encoded.metadata["nulls"]),
            )
            if not need_plan:
                return permutation, None
            plan = replace(self._plan(encoded, "argsort"),
                           workspace_reused=False, runtime_capacity=0)
        else:
            permutation, reused, capacity = self.runtime.argsort(encoded.words)
            if not need_plan:
                return permutation, None
            plan = replace(self._plan(encoded, "argsort"),
                           workspace_reused=reused, runtime_capacity=capacity)
        return permutation, plan

    def argsort(self, keys: object, *, descending: object = False,
                nulls: object = "last") -> np.ndarray:
        """Return the stable exact permutation for one or more key fields."""
        permutation, plan = self._argsort_core(
            keys, descending=descending, nulls=nulls, need_plan=self.record_plan,
        )
        self._last_plan = plan
        return permutation

    def lexargsort(self, *key_fields: object, descending: object = False,
                   nulls: object = "last") -> np.ndarray:
        return self.argsort(tuple(key_fields), descending=descending, nulls=nulls)

    def apply(self, payload: object, permutation: object, *, axis: int = 0):
        return apply_order(payload, permutation, axis=axis)

    def _resolve_keys(self, payload: object, keys: object | None,
                      key: KeyFunction | None) -> object:
        if keys is not None and key is not None:
            raise ValueError("provide at most one of keys= or key=")
        selected_key = key if key is not None else (None if keys is not None else self.key)
        resolved = (_materialize(payload, selected_key) if selected_key is not None
                   else (payload if keys is None else keys))
        return _normalize_keys(resolved)

    @staticmethod
    def _payload_size(payload: object, axis: int) -> int:
        return (int(payload.shape[axis]) if isinstance(payload, np.ndarray)
                else len(payload))  # type: ignore[arg-type]

    def select(self, payload: object, rank: int, *, keys: object | None = None,
               key: KeyFunction | None = None, descending: object = False,
               nulls: object = "last", axis: int = 0):
        """Return one exact stable order statistic without a full permutation."""
        materialized = self._resolve_keys(payload, keys, key)
        size = _key_size(materialized)
        if size != self._payload_size(payload, axis):
            raise ValueError("payload length and key length differ")
        selected_rank = operator.index(rank)
        if selected_rank < 0:
            selected_rank += size
        if selected_rank < 0 or selected_rank >= size:
            raise IndexError("order-statistic rank is out of range")
        fitted_index, fitted_hint, fitted_attempted = self._try_fitted_atom(
            materialized, selected_rank, descending=descending, nulls=nulls,
        )
        if fitted_attempted:
            # An atom probe has no continuous magnitude: hit -> exact,
            # miss -> the reference distribution was fully wrong here.
            self._record_reference(fitted_index is not None,
                                   drift=0.0 if fitted_index is not None else 1.0)
        if fitted_index is not None:
            values = np.asarray(materialized)
            fitted = EncodedKeys(
                codec=_codec_name(values),
                order_name="fitted exact atom probe",
                size=size,
                source=np.ascontiguousarray(values),
                metadata={"descending": bool(descending), "nulls": nulls},
            )
            self._publish_plan(replace(
                self._plan(fitted, "select"),
                kernel="native-fitted-atom-select",
                output_bytes=0,
                workspace_bytes=0,
                workspace_reused=True,
                reference_used=True,
                reference_hit=True,
                reference_hint=fitted_hint,
                reason=("fitted quantile plateau proposed a pivot; an exact native "
                        "count proved that the requested rank lies in its equality class"),
            ))
            return _gather_one(payload, fitted_index, axis)
        interval_index: int | None = None
        interval_hint = ""
        interval_attempted = False
        drift_report: DriftReport | None = None
        interval_reused = False
        interval_capacity = 0
        if not fitted_attempted:
            (interval_index, interval_hint, interval_attempted, drift_report,
             interval_reused, interval_capacity) = self._try_fitted_interval(
                materialized, selected_rank, descending=descending, nulls=nulls,
            )
            if interval_attempted:
                # An interval probe reports a continuous mismatch magnitude
                # even on a hit; feed that into the persistent EWMA instead
                # of collapsing it to a binary hit/miss signal.
                self._record_reference(
                    interval_index is not None,
                    drift=1.0 if drift_report is None else drift_report.score,
                )
        if interval_index is not None:
            values = np.asarray(materialized)
            fitted = EncodedKeys(
                codec="float64-total-order",
                order_name="fitted exact quantile-range selection",
                size=size,
                source=np.ascontiguousarray(values),
                metadata={"descending": bool(descending), "nulls": nulls},
            )
            self._publish_plan(replace(
                self._plan(fitted, "select"),
                kernel="native-fitted-range-select",
                output_bytes=0,
                workspace_reused=interval_reused,
                runtime_capacity=interval_capacity,
                reference_used=True,
                reference_hit=True,
                reference_hint=interval_hint,
                drift_score=0.0 if drift_report is None else drift_report.score,
                drifted=False if drift_report is None else drift_report.drifted,
                reason=("fitted quantile bounds were checked on the later array; "
                        "stable radix selection ran only inside the proven rank range"),
            ))
            return _gather_one(payload, interval_index, axis)
        reference_attempted = fitted_attempted or interval_attempted
        reference_hint = fitted_hint if fitted_attempted else interval_hint
        drift_score = (1.0 if fitted_attempted else
                       (0.0 if drift_report is None else drift_report.score))
        drifted = reference_attempted and (
            fitted_attempted or drift_report is None or drift_report.drifted
        )
        encoded = (self._fused_scalar_encoding(
            materialized, descending=descending, nulls=nulls,
        ) or self.encode(materialized, descending=descending, nulls=nulls))
        plan = self._plan(encoded, "select")
        if encoded.variable_width:
            index = self.index(payload, keys=materialized, nulls=nulls, axis=axis)
            permutation = (index._descending_permutation()
                           if bool(descending) else index.permutation)
            source_index = int(permutation[selected_rank])
            self._publish_plan(replace(
                index.plan,
                operation="select",
                reason="variable-width fallback builds a complete stable permutation",
            ))
        else:
            fused_scalar = (encoded.codec in {"int64", "uint64"} and
                            isinstance(encoded.source, np.ndarray) and
                            encoded.word_count == 0)
            if fused_scalar:
                source_index, reused, capacity = self.runtime.select_scalar(
                    encoded.source, selected_rank,
                    bool(encoded.metadata["descending"]),
                )
                kernel = "native-fused-msd-radix-select"
                reason = ("codec transform is fused into MSD filtering; only the "
                          "bucket containing the rank survives")
            else:
                source_index, reused, capacity = self.runtime.select(
                    encoded.words, selected_rank,
                )
                kernel = "native-msd-radix-select"
                reason = "MSD filtering follows only the bucket containing the rank"
            self._publish_plan(replace(
                plan,
                kernel=kernel,
                output_bytes=0,
                workspace_reused=reused,
                runtime_capacity=capacity,
                reason=reason,
                reference_used=reference_attempted,
                fallback_used=reference_attempted,
                reference_hint=reference_hint,
                drift_score=drift_score,
                drifted=drifted,
            ))
        return _gather_one(payload, source_index, axis)

    def median(self, payload: object, *, keys: object | None = None,
               key: KeyFunction | None = None, method: str = "lower",
               descending: object = False, nulls: object = "last", axis: int = 0):
        """Return the lower or higher exact payload median order statistic."""
        materialized = self._resolve_keys(payload, keys, key)
        size = _key_size(materialized)
        if size == 0:
            raise ValueError("median of an empty input")
        if method == "lower":
            rank = (size-1)//2
        elif method == "higher":
            rank = size//2
        else:
            raise ValueError("method must be 'lower' or 'higher'")
        return self.select(
            payload, rank, keys=materialized, descending=descending,
            nulls=nulls, axis=axis,
        )

    def minmax(self, payload: object, *, keys: object | None = None,
               key: KeyFunction | None = None, descending: object = False,
               nulls: object = "last", axis: int = 0) -> tuple[object, object]:
        """Return the exact first and last endpoints of the stable order."""
        materialized = self._resolve_keys(payload, keys, key)
        size = _key_size(materialized)
        if size == 0:
            raise ValueError("minmax of an empty input")
        if size != self._payload_size(payload, axis):
            raise ValueError("payload length and key length differ")
        encoded = (self._fused_scalar_encoding(
            materialized, descending=descending, nulls=nulls,
        ) or self.encode(materialized, descending=descending, nulls=nulls))
        plan = self._plan(encoded, "minmax")
        if encoded.variable_width:
            index = self.index(payload, keys=materialized, nulls=nulls, axis=axis)
            permutation = (index._descending_permutation()
                           if bool(descending) else index.permutation)
            minimum_index = int(permutation[0])
            maximum_index = int(permutation[-1])
            self._publish_plan(replace(
                index.plan,
                operation="minmax",
                reason="variable-width fallback reads endpoints of a stable permutation",
            ))
        else:
            fused_scalar = (encoded.codec in {"int64", "uint64"} and
                            isinstance(encoded.source, np.ndarray) and
                            encoded.word_count == 0)
            if fused_scalar:
                minimum_index, maximum_index = self.runtime.minmax_scalar(
                    encoded.source, bool(encoded.metadata["descending"]),
                )
                kernel = "native-fused-scalar-minmax"
                reason = "codec transform and endpoint scan execute in one native pass"
            else:
                minimum_index, maximum_index = self.runtime.minmax(encoded.words)
                kernel = "native-lex-minmax-scan"
                reason = "one lexicographic scan finds stable order endpoints"
            self._publish_plan(replace(
                plan,
                kernel=kernel,
                output_bytes=2*np.dtype(np.uintp).itemsize,
                workspace_bytes=0,
                workspace_reused=True,
                reason=reason,
            ))
        return (_gather_one(payload, minimum_index, axis),
                _gather_one(payload, maximum_index, axis))

    def minimum(self, payload: object, **options: object):
        return self.minmax(payload, **options)[0]

    def maximum(self, payload: object, **options: object):
        return self.minmax(payload, **options)[1]

    def _partial_order(self, payload: object, k: int, *, keys: object | None,
                       key: KeyFunction | None, descending: bool,
                       nulls: object, axis: int):
        materialized = self._resolve_keys(payload, keys, key)
        size = _key_size(materialized)
        if size != self._payload_size(payload, axis):
            raise ValueError("payload length and key length differ")
        count = max(0, min(operator.index(k), size))
        encoded = self.encode(materialized, descending=descending, nulls=nulls)
        operation = "top_k" if descending else "bottom_k"
        plan = self._plan(encoded, operation)
        if encoded.variable_width:
            index = self.index(payload, keys=materialized, nulls=nulls, axis=axis)
            result = index.top_k(count) if descending else index.bottom_k(count)
            executed = self._last_plan if self._last_plan is not None else index.plan
            self._publish_plan(replace(
                executed,
                operation=operation,
                output_bytes=count*np.dtype(np.uintp).itemsize,
                reason="variable-width fallback sorts fully and gathers the requested prefix",
            ))
            return result
        indices, reused, capacity = self.runtime.bottom_k(encoded.words, count)
        self._publish_plan(replace(
            plan,
            kernel="native-msd-select-lsd-subset",
            output_bytes=count*np.dtype(np.uintp).itemsize,
            workspace_reused=reused,
            runtime_capacity=capacity,
            reason=("MSD selection finds the boundary, then stable LSD radix sorts "
                    f"only {count} retained indices"),
        ))
        return _gather_subset(payload, indices, axis)

    def bottom_k(self, payload: object, k: int, *, keys: object | None = None,
                 key: KeyFunction | None = None, nulls: object = "last",
                 axis: int = 0):
        """Return up to k smallest payloads in stable ascending order."""
        return self._partial_order(
            payload, k, keys=keys, key=key, descending=False,
            nulls=nulls, axis=axis,
        )

    def top_k(self, payload: object, k: int, *, keys: object | None = None,
              key: KeyFunction | None = None, nulls: object = "last",
              axis: int = 0):
        """Return up to k largest payloads in stable descending order."""
        return self._partial_order(
            payload, k, keys=keys, key=key, descending=True,
            nulls=nulls, axis=axis,
        )

    def sort(self, payload: object, *, keys: object | None = None,
             key: KeyFunction | None = None, descending: object = False,
             nulls: object = "last", axis: int = 0):
        """Stably order a payload using explicit, configured, or identity keys."""
        if keys is not None and key is not None:
            raise ValueError("provide at most one of keys= or key=")
        selected_key = key if key is not None else (None if keys is not None else self.key)
        if (keys is None and selected_key is None and isinstance(payload, np.ndarray) and
                payload.ndim == 1 and payload.dtype == np.dtype(np.float64) and
                isinstance(descending, (bool, np.bool_)) and nulls == "last"):
            # Preserve the existing direct-value C kernel and its exact fast
            # paths. Other domains use the universal permutation/gather route.
            contiguous = np.ascontiguousarray(payload)
            output, reused, capacity = self.runtime.sort_float(contiguous)
            if bool(descending):
                finite = np.count_nonzero(~np.isnan(output))
                output[:finite] = output[:finite][::-1]
            self._publish_plan(replace(
                self._direct_float_plan(contiguous),
                workspace_reused=reused,
                runtime_capacity=capacity,
            ))
            return output
        materialized = self._resolve_keys(payload, keys, key)
        permutation, plan = self._argsort_core(
            materialized, descending=descending, nulls=nulls, need_plan=True,
        )
        output = self.apply(payload, permutation, axis=axis)
        self._publish_plan(replace(plan, operation="sort"))
        return output

    def index(self, payload: object, *, keys: object | None = None,
              key: KeyFunction | None = None, nulls: object = "last",
              axis: int = 0, level: str = "permutation") -> OrderIndex:
        """Build reusable exact order state for a payload snapshot.

        ``level`` controls what is built *eagerly*, from cheapest to most
        complete: ``"permutation"`` (keys plus the ascending permutation,
        the default), ``"bidirectional"`` (adds the inverse permutation and
        a stable descending view), ``"runs"`` (adds equal-key run
        boundaries), or ``"aggregates"`` (adds the cached sorted-key array
        used by :meth:`OrderIndex.between`). Every operation stays available
        at every level; unlisted state is simply computed and cached lazily
        on first use instead of at construction time.
        """
        if level not in _INDEX_LEVELS:
            raise ValueError(f"level must be one of {_INDEX_LEVELS}")
        materialized = self._resolve_keys(payload, keys, key)
        if _key_size(materialized) != self._payload_size(payload, axis):
            raise ValueError("payload length and key length differ")
        retained_keys = _snapshot_keys(materialized)
        permutation, argsort_plan = self._argsort_core(
            retained_keys, nulls=nulls, need_plan=True,
        )
        plan = replace(argsort_plan, operation="index")
        self._publish_plan(plan)
        result = OrderIndex(self, payload, retained_keys, permutation, plan,
                            axis=axis, nulls=nulls, level=level)
        if level in ("bidirectional", "runs", "aggregates"):
            _ = result.inverse_permutation
            _ = result._descending_permutation()
        if level in ("runs", "aggregates"):
            _ = result.runs
        if level == "aggregates":
            try:
                _ = result._sorted_values()
            except TypeError:
                pass
        return result

    def between(self, payload: object, lower: object, upper: object, *,
               keys: object | None = None, key: KeyFunction | None = None,
               inclusive: str = "both", nulls: object = "last", axis: int = 0):
        """One-shot exact range count and stable gather for ``[lower,upper]``."""
        index = self.index(payload, keys=keys, key=key, nulls=nulls, axis=axis)
        return index.between(lower, upper, inclusive=inclusive)

    def quantile_partition_sort(self, values: object, *, descending: object = False,
                                buckets: int | None = None) -> np.ndarray:
        """Prototype: fitted quantile-guided partition sort (Phase 5 roadmap).

        Splits a float64 array into equal-width buckets over the fitted
        reference profile's value range (``knots[0]``..``knots[-1]``), then
        sorts each bucket with the same exact native kernel ``Order.sort``
        uses. This is deliberately exact **by construction**, not by
        verification: every element is assigned to its bucket by a real
        arithmetic comparison against the fitted range on the actual input,
        so a drifted or skewed distribution can only produce unbalanced
        buckets (a performance cost, worse for skew since these are
        equal-*width*, not equal-*probability*, buckets); it cannot misorder
        the output, because concatenating exactly-sorted, non-overlapping,
        ascending buckets is exactly sorted regardless of how those buckets
        were chosen or how unevenly populated they are. Falls back to
        :meth:`sort`'s universal exact radix path when there is no fitted
        reference profile, the input is too small to partition usefully, or
        the fitted range collapses to zero width (a near-constant
        reference).

        Honest performance note: measured on this repository's development
        hardware (32-core, N up to 10M matched/drifted Gaussians), this
        Python-orchestrated prototype does **not** currently beat
        ``Order.sort``'s single native call — seeing full numbers in
        ``ORDER_ENGINE_RESULTS.md``, the per-bucket Python-level dispatch
        (one native call per bucket, plus the array bookkeeping around it)
        outweighs the reduced per-bucket digit-pass work, especially since
        ``Order.sort`` already parallelizes internally via OpenMP above its
        own size threshold. A version that could win would need the
        bucket-scatter and per-bucket sort fused into one native call
        instead of ``n_buckets`` separate ones; that is native-code work
        this prototype intentionally leaves for a later pass. This method
        exists to make that trade-off measurable and to demonstrate the
        general continuous-distribution counterpart to the single-rank
        atom/interval probes ``select`` already uses — it has not replaced
        the default ``sort`` fast path, so call it explicitly.
        """
        contiguous = np.ascontiguousarray(values, dtype=np.float64)
        if contiguous.ndim != 1:
            raise ValueError("quantile_partition_sort requires a one-dimensional array")
        if not isinstance(descending, (bool, np.bool_)):
            raise TypeError("descending must be bool")
        partitioned = self._try_quantile_partition_sort(
            contiguous, descending=bool(descending), buckets=buckets,
        )
        if partitioned is not None:
            return partitioned
        return self.sort(contiguous, descending=bool(descending))

    def _try_quantile_partition_sort(self, contiguous: np.ndarray, *, descending: bool,
                                     buckets: int | None) -> np.ndarray | None:
        """Bucket assignment uses O(1)-per-element arithmetic, not search.

        An earlier version assigned buckets with ``np.searchsorted`` against
        exact fitted quantile edges (equal-*probability* buckets). Measured
        on 2M-10M element Gaussians, that per-element binary search alone
        cost more than this whole method's native-sort baseline (~48ms of
        searchsorted vs. ~8-22ms for a full direct sort) because a
        data-dependent binary search per element does not vectorize the way
        a single subtract/multiply/cast does. Using the fitted range
        (``profile.knots[0]``/``knots[-1]``) for equal-*width* buckets is
        vectorized and cheap, at the cost of weaker balance for a strongly
        skewed reference (documented in ``ORDER_ENGINE_RESULTS.md``) --
        exactness never depends on balance, only performance does.
        """
        profile = self.reference_profile
        if profile is None or contiguous.size < 4096:
            return None
        finite_mask = ~np.isnan(contiguous)
        finite = contiguous[finite_mask]
        nan_count = int(contiguous.size-finite.size)
        if finite.size < 4096:
            return None
        n_buckets = buckets if buckets is not None else max(2, min(16, finite.size//4096))
        n_buckets = operator.index(n_buckets)
        if n_buckets < 2:
            return None
        lower_bound = float(profile.knots[0])
        upper_bound = float(profile.knots[-1])
        if not (np.isfinite(lower_bound) and np.isfinite(upper_bound)
                and upper_bound > lower_bound):
            return None
        scale = n_buckets/(upper_bound-lower_bound)
        bucket_id = np.clip(
            ((finite-lower_bound)*scale).astype(np.intp), 0, n_buckets-1,
        )
        order = np.argsort(bucket_id)  # unstable: values are fully re-sorted per bucket anyway
        sorted_bucket_id = bucket_id[order]
        bucket_count = n_buckets
        boundaries = np.searchsorted(sorted_bucket_id, np.arange(bucket_count+1))
        out = np.empty(contiguous.size, dtype=np.float64)
        cursor = 0
        max_bucket_fraction = 0.0
        for bucket in range(bucket_count):
            start, end = int(boundaries[bucket]), int(boundaries[bucket+1])
            count = end-start
            if count == 0:
                continue
            max_bucket_fraction = max(max_bucket_fraction, count/finite.size)
            bucket_values = np.ascontiguousarray(finite[order[start:end]])
            sorted_bucket, _reused, _capacity = self.runtime.sort_float(bucket_values)
            out[cursor:cursor+count] = sorted_bucket
            cursor += count
        if descending:
            out[:cursor] = out[:cursor][::-1]
        if nan_count:
            out[cursor:] = np.nan
        # Balance telemetry: an even split puts 1/n_buckets in the largest
        # bucket; a collapsed/degenerate partition concentrates almost
        # everything in one bucket (drift cost, not a correctness issue).
        drift = max(0.0, max_bucket_fraction-1.0/bucket_count)
        self._publish_plan(OrderPlan(
            operation="sort", kernel="native-quantile-partition-sort",
            codec="float64-total-order",
            order_name="IEEE-754 numeric total order with NaNs last",
            size=int(contiguous.size), word_count=1, exact=True, stable=True,
            missing_count=nan_count, output_bytes=contiguous.nbytes,
            workspace_bytes=contiguous.nbytes, reference_warmed=True,
            reason=(f"{bucket_count} fitted quantile buckets each sorted by the exact "
                    "native kernel; concatenation is exact regardless of balance"),
            reference_used=True, reference_hit=True,
            fallback_used=False, drift_score=min(1.0, drift), drifted=drift > 0.15,
        ))
        return out

    def strings(self, values: object, **options: object) -> np.ndarray:
        return radix_string_argsort(values, **options)

    def bytes(self, data: object, offsets: object, *, descending: bool = False) -> np.ndarray:
        return radix_bytes_argsort(data, offsets, descending=descending)

    def morton_encode(self, points: object, **options: object):
        return morton_encode(points, **options)

    def morton_argsort(self, points: object, **options: object) -> np.ndarray:
        return morton_argsort(points, **options)

    def hilbert_encode(self, points: object, **options: object):
        return hilbert_encode(points, **options)

    def hilbert_argsort(self, points: object, **options: object) -> np.ndarray:
        return hilbert_argsort(points, **options)


# Stateless default engine for callers that do not need fitted/indexed state.
order = Order()
