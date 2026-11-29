from __future__ import annotations

import importlib
from typing import Any


def load_path(path: str) -> Any:
    module, _, name = path.rpartition(".")
    if not module:
        raise ValueError(f"{path!r} is not a dotted path")
    return getattr(importlib.import_module(module), name)