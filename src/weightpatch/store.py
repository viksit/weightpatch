"""Git-friendly `.weightpatch/` directory and append-only JSONL ledger (`ledger.jsonl`).

Stores each compiled `.wsk` binary alongside a plain-text audit record so developers
can inspect active/historical patches with `wsk status`, `wsk log`, or `git status`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from weightpatch.format import Patch, inspect_wsk, load_wsk


class PatchStore:
    """Manages a `.weightpatch/` folder with `.wsk` binaries and an append-only `ledger.jsonl`."""

    def __init__(self, root: str | Path = ".weightpatch"):
        self.root = Path(root)
        self.ledger_path = self.root / "ledger.jsonl"

    def ensure(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root

    def patch_path(self, name: str) -> Path:
        safe = "".join(c if (c.isalnum() or c in "-_.") else "-" for c in name).strip("-") or "patch"
        return self.root / f"{safe}.wsk"

    def commit(
        self,
        patch: Patch,
        *,
        reason: str = "",
        norm_ratio: float | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Path:
        """Save a `.wsk` file and append a `commit` event to `ledger.jsonl`."""
        self.ensure()
        path = self.patch_path(patch.name)
        patch.save(path, dtype=dtype)
        hdr = inspect_wsk(path)
        event = {
            "at": round(time.time(), 3),
            "action": "commit",
            "name": patch.name,
            "patch_id": hdr["patch_id"],
            "file": path.name,
            "file_kb": round(hdr["file_nbytes"] / 1024.0, 2),
            "model_id": patch.model_id,
            "rank": patch.total_rank,
            "norm_ratio": round(float(norm_ratio), 6) if norm_ratio is not None else None,
            "reason": reason or patch.description,
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
        return path

    def record_revert(self, name: str, *, delete_file: bool = False) -> None:
        """Append a `revert` event to `ledger.jsonl` and optionally delete the `.wsk` file."""
        self.ensure()
        path = self.patch_path(name)
        if delete_file and path.exists():
            path.unlink()
        event = {
            "at": round(time.time(), 3),
            "action": "revert",
            "name": name,
            "deleted_file": bool(delete_file),
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")

    def list_patches(self) -> list[dict[str, Any]]:
        """Inspect all `.wsk` files currently present in `.weightpatch/`."""
        if not self.root.exists():
            return []
        rows: list[dict[str, Any]] = []
        for p in sorted(self.root.glob("*.wsk")):
            hdr = inspect_wsk(p)
            rows.append({
                "name": hdr["name"],
                "patch_id": hdr["patch_id"],
                "file": str(p),
                "file_kb": round(hdr["file_nbytes"] / 1024.0, 2),
                "model_id": hdr["model_id"],
                "rank": sum(int(e["v_shape"][1]) for e in hdr["entries"]),
                "layers": [e["module_path"] for e in hdr["entries"]],
                "description": hdr.get("description", ""),
            })
        return rows

    def load_all(self) -> list[Patch]:
        """Load and verify every `.wsk` patch in `.weightpatch/`."""
        if not self.root.exists():
            return []
        return [load_wsk(p) for p in sorted(self.root.glob("*.wsk"))]

    def read_ledger(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the most recent `limit` ledger events (newest last)."""
        if not self.ledger_path.exists():
            return []
        lines = [ln for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        events = [json.loads(ln) for ln in lines[-limit:]]
        return events
