"""Unity 6 LTS OpenXR Pedestrian VR Bridge & Causal Comfort Transformer."""
from __future__ import annotations

from openxr_vr.comfort_transformer import (
    COMFORT_FEATURE_NAMES,
    FEATURE_NAMES,
    CausalComfortHesitationEncoder,
    ComfortHesitationTransformer,
    compute_head_yaw_entropy,
)
from openxr_vr.zmq_lsl_bridge import (
    HeadlessOpenXrMockClient,
    OpenXrZmqLslBridge,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "COMFORT_FEATURE_NAMES",
    "FEATURE_NAMES",
    "compute_head_yaw_entropy",
    "ComfortHesitationTransformer",
    "CausalComfortHesitationEncoder",
    "OpenXrZmqLslBridge",
    "HeadlessOpenXrMockClient",
]
