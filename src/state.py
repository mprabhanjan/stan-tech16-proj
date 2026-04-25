"""
Lightweight JSON-backed pipeline state shared across notebooks.
Each notebook reads what it needs, writes what it produced.
This lets any notebook run in isolation for debugging.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_DEFAULT_PATH = Path(__file__).parent.parent / "pipeline_state.json"


class PipelineState:
    def __init__(self, path: str | Path = _DEFAULT_PATH):
        self._path = Path(path)
        self._data: dict[str, Any] = {}
        if self._path.exists():
            with open(self._path) as f:
                self._data = json.load(f)

    # ── accessors ──────────────────────────────────────────────────────────────

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self._save()

    def update(self, mapping: dict[str, Any]) -> None:
        self._data.update(mapping)
        self._save()

    def require(self, *keys: str) -> None:
        """Raise an informative error if any key is missing."""
        missing = [k for k in keys if k not in self._data]
        if missing:
            raise KeyError(
                f"State is missing required keys: {missing}\n"
                f"Available keys: {list(self._data.keys())}\n"
                f"Run the preceding notebook(s) first, or set the values manually."
            )

    # ── persistence ────────────────────────────────────────────────────────────

    def _save(self) -> None:
        with open(self._path, "w") as f:
            json.dump(self._data, f, indent=2)

    def reset(self) -> None:
        """Clear the state file. Call from the orchestrator to start fresh."""
        self._data = {}
        self._save()

    def as_dict(self) -> dict[str, Any]:
        return dict(self._data)

    def __repr__(self) -> str:
        return f"PipelineState(keys={list(self._data.keys())})"
