"""Device capability and TileLang-MUSA / MATE availability checks for Moore Threads MTT S5000 (MP31)."""

from __future__ import annotations

import os
import torch


def is_musa_available() -> bool:
    return bool(hasattr(torch, "musa") and torch.musa.is_available())


def tilelang_available() -> bool:
    if os.environ.get("PHYSTORY_MUSA_TILELANG", "1") == "0":
        return False
    try:
        import tilelang  # noqa: F401
        return True
    except Exception:
        return False


def mate_available() -> bool:
    try:
        import mate  # noqa: F401
        return True
    except Exception:
        return False
