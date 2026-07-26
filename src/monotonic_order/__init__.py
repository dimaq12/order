"""Public Python API for MonotonicOrder."""

from ._api import (
    MonotonicOrder,
    HilbertEncoding,
    MortonEncoding,
    apply_order,
    enum_keys,
    hilbert_argsort,
    hilbert_encode,
    is_sorted,
    morton_argsort,
    morton_encode,
    radix_bytes_argsort,
    radix_string_argsort,
    unique,
)
from ._engine import (
    AutoOrderCodec,
    DriftReport,
    EncodedKeys,
    HilbertOrderCodec,
    MortonOrderCodec,
    Order,
    OrderCodec,
    OrderIndex,
    OrderPlan,
    OrderRuntime,
    PlannerStats,
    ReferenceProfile,
    RunMetadata,
    RuntimeStats,
    order,
)

__version__ = "1.0.0"

# Transitional source compatibility. New code should use MonotonicOrder.
IdealOrder = MonotonicOrder

__all__ = [
    "MonotonicOrder",
    "AutoOrderCodec",
    "DriftReport",
    "EncodedKeys",
    "HilbertOrderCodec",
    "MortonOrderCodec",
    "Order",
    "OrderCodec",
    "OrderIndex",
    "OrderPlan",
    "OrderRuntime",
    "PlannerStats",
    "ReferenceProfile",
    "RunMetadata",
    "RuntimeStats",
    "order",
    "IdealOrder",
    "HilbertEncoding",
    "MortonEncoding",
    "apply_order",
    "enum_keys",
    "hilbert_argsort",
    "hilbert_encode",
    "is_sorted",
    "morton_argsort",
    "morton_encode",
    "radix_bytes_argsort",
    "radix_string_argsort",
    "unique",
    "__version__",
]
