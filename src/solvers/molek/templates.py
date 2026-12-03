"""Canonical 24x32 grayscale corner rank templates for MOLEK-SYNTEZ Solitaire."""

from __future__ import annotations

import base64
import zlib

import numpy as np
from numpy.typing import NDArray

PATCH_OFFSET_X = 5
PATCH_OFFSET_Y = 5
PATCH_WIDTH = 32
PATCH_HEIGHT = 24

_COMPRESSED_TEMPLATES: dict[str, str] = {
    "6": "eNpjYKAD+A8HMBEdGCBCHiGOrALVdOLkcbuO1vLo/iNVnjr+Hxh5bPFLmjwNAQDjzJKJ",
    "7": "eNpjYKA5+I8CIGI6MECkPMIk7Objk8emkhx52po+uG0feHkaAQAHvWa1",
    "8": "eNpjYKAD+A8HMBEdGCBCHiGOrALV9MEsj81/pMiPdP/TFAAAs06efQ==",
    "9": "eNpjYKAD+A8HMBEdGCBCHiGOrALV9MEsj+w/8uQxbaKnPDX9T2z6oBsAAAlQkok=",
    "10": "eNpjYKA5+A8GCBaMBwI6RMhDxGEkgo9qw1CRR1VJuvzQ9T+2+CVOnoYAAICT53E=",
    "V": "eNpjYKA5+A8EmGwdCCBbnpD5o/KYKrDLEpaHyOCWJSyPz2zi5GkEAAwYieE=",
    "D": "eNpjYKA5+A8HyKI6EECkPAMSjc18YuRxqSBeHruKUXnC8tjjmDh5mgIABEehyQ==",
    "K": "eNpjYKA5+A8EmGwdCCBbnpD52OSxydJHHgZwhQ8h+YF2P3XCnzx5mgIAxECZ0Q==",
    "T": "eNpjYKA5+I8GIKI6EEC2PCHzsaki5MpR+cErTyMAAKr3efE=",
}


def load_molek_templates() -> dict[str, NDArray[np.float32]]:
    """Decode the 9 rank templates (`6..T`) as (24, 32) float32 arrays in [0, 1]."""
    result: dict[str, NDArray[np.float32]] = {}
    for rank, payload in _COMPRESSED_TEMPLATES.items():
        raw = zlib.decompress(base64.b64decode(payload))
        arr = np.frombuffer(raw, dtype=np.uint8).reshape((PATCH_HEIGHT, PATCH_WIDTH))
        result[rank] = arr.astype(np.float32) / 255.0
    return result
