"""Zero-pickle, content-addressed .wsk v1 binary container for reversible rank-r weight patches.

Binary layout (little-endian):
  [0..4)             : Magic bytes b"WSK1"
  [4..8)             : uint32 header length H
  [8..8+H)           : UTF-8 JSON header (metadata, model fingerprint, layer descriptors, payload_sha256)
  [8+H..EOF)         : Packed contiguous tensor bytes (BF16 / FP16 / FP32)

Design guarantees:
  - Zero pickle / zero arbitrary code execution on load.
  - SHA-256 verified payload integrity on every read.
  - Content-addressed patch_id for Git-friendly versioning and deduplication.
"""
from __future__ import annotations

import hashlib
import json
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

MAGIC = b"WSK1"

_DTYPE_TO_STR = {
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
    torch.float32: "fp32",
}
_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}
_DTYPE_BYTES = {
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.float32: 4,
}


@dataclass(frozen=True)
class LayerDelta:
    """One low-rank weight update: DeltaW = scale * (v @ k.T), where v is [d_out, r] and k is [d_in, r]."""

    module_path: str
    v: torch.Tensor  # [d_out, r] (or [d_out] for r=1, normalized to 2D internally)
    k: torch.Tensor  # [d_in, r]  (or [d_in]  for r=1, normalized to 2D internally)
    gain: float

    def __post_init__(self) -> None:
        v2 = self.v.unsqueeze(1) if self.v.ndim == 1 else self.v
        k2 = self.k.unsqueeze(1) if self.k.ndim == 1 else self.k
        if v2.ndim != 2 or k2.ndim != 2:
            raise ValueError(f"Expected 1D or 2D factors, got v={tuple(self.v.shape)}, k={tuple(self.k.shape)}")
        if v2.shape[1] != k2.shape[1]:
            raise ValueError(f"Rank mismatch: v rank {v2.shape[1]} != k rank {k2.shape[1]}")
        object.__setattr__(self, "v", v2.detach().cpu().contiguous())
        object.__setattr__(self, "k", k2.detach().cpu().contiguous())
        object.__setattr__(self, "gain", float(self.gain))

    @property
    def rank(self) -> int:
        return int(self.v.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.v.shape[0]), int(self.k.shape[0]))

    def nbytes(self, dtype: torch.dtype = torch.bfloat16) -> int:
        b = _DTYPE_BYTES[dtype]
        return (self.v.numel() + self.k.numel()) * b


@dataclass(frozen=True)
class Patch:
    """Immutable, portable, content-addressed weight patch (.wsk)."""

    name: str
    deltas: tuple[LayerDelta, ...]
    model_id: str = "generic"
    model_revision: str = ""
    description: str = ""
    created_at: float = field(default_factory=lambda: round(time.time(), 3))
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.deltas:
            raise ValueError("Patch must contain at least one LayerDelta")
        object.__setattr__(self, "deltas", tuple(self.deltas))

    @property
    def total_rank(self) -> int:
        return sum(d.rank for d in self.deltas)

    def size_bytes(self, dtype: torch.dtype = torch.bfloat16) -> int:
        return sum(d.nbytes(dtype) for d in self.deltas)

    def fingerprint(self, dtype: torch.dtype = torch.bfloat16) -> str:
        """Deterministic SHA-256 content ID over all layer paths, gains, and factor bytes."""
        h = hashlib.sha256()
        h.update(self.model_id.encode("utf-8"))
        for d in self.deltas:
            h.update(d.module_path.encode("utf-8"))
            h.update(struct.pack("<d", d.gain))
            h.update(_tensor_to_bytes(d.v.to(dtype)))
            h.update(_tensor_to_bytes(d.k.to(dtype)))
        return h.hexdigest()[:16]

    def save(self, path: str | Path, dtype: torch.dtype = torch.bfloat16) -> Path:
        return save_wsk(self, path, dtype=dtype)

    @classmethod
    def load(cls, path: str | Path) -> "Patch":
        return load_wsk(path)


def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    c = t.detach().cpu().contiguous()
    return c.view(torch.uint8).numpy().tobytes()


def _bytes_to_tensor(raw: bytes, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return u8.view(dtype).reshape(shape).clone()


def save_wsk(patch: Patch, path: str | Path, dtype: torch.dtype = torch.bfloat16) -> Path:
    """Serialize a Patch into a zero-pickle, SHA-256 verified .wsk v1 file."""
    if dtype not in _DTYPE_TO_STR:
        raise ValueError(f"Unsupported .wsk dtype: {dtype}")
    dtype_str = _DTYPE_TO_STR[dtype]
    chunks: list[bytes] = []
    entries: list[dict[str, Any]] = []
    offset = 0

    for d in patch.deltas:
        v_bytes = _tensor_to_bytes(d.v.to(dtype))
        k_bytes = _tensor_to_bytes(d.k.to(dtype))
        v_off = offset
        offset += len(v_bytes)
        k_off = offset
        offset += len(k_bytes)
        chunks.append(v_bytes)
        chunks.append(k_bytes)
        entries.append({
            "module_path": d.module_path,
            "dtype": dtype_str,
            "v_shape": list(d.v.shape),
            "k_shape": list(d.k.shape),
            "v_offset": v_off,
            "v_nbytes": len(v_bytes),
            "k_offset": k_off,
            "k_nbytes": len(k_bytes),
            "gain": d.gain,
        })

    payload = b"".join(chunks)
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    header = {
        "format": "wsk-v1",
        "name": patch.name,
        "patch_id": patch.fingerprint(dtype),
        "model_id": patch.model_id,
        "model_revision": patch.model_revision,
        "description": patch.description,
        "created_at": patch.created_at,
        "metadata": patch.metadata,
        "payload_sha256": payload_sha256,
        "payload_nbytes": len(payload),
        "entries": entries,
    }
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)
    tmp_path.replace(out_path)
    return out_path


def inspect_wsk(path: str | Path) -> dict[str, Any]:
    """Read and validate ONLY the JSON header of a .wsk file without allocating tensors."""
    raw = Path(path).read_bytes()
    if len(raw) < 8 or raw[:4] != MAGIC:
        raise ValueError(f"Not a valid WSK1 file: {path}")
    header_len = struct.unpack("<I", raw[4:8])[0]
    if 8 + header_len > len(raw):
        raise ValueError(f"Corrupted WSK1 header length in {path}")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    payload = raw[8 + header_len :]
    actual_sha = hashlib.sha256(payload).hexdigest()
    if actual_sha != header.get("payload_sha256"):
        raise ValueError(f"WSK1 SHA-256 mismatch in {path}: expected {header.get('payload_sha256')}, got {actual_sha}")
    header["file_nbytes"] = len(raw)
    return header


def load_wsk(path: str | Path) -> Patch:
    """Load and cryptographically verify a .wsk v1 file with zero pickle."""
    raw = Path(path).read_bytes()
    if len(raw) < 8 or raw[:4] != MAGIC:
        raise ValueError(f"Not a valid WSK1 file: {path}")
    header_len = struct.unpack("<I", raw[4:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    payload = raw[8 + header_len :]
    actual_sha = hashlib.sha256(payload).hexdigest()
    if actual_sha != header.get("payload_sha256"):
        raise ValueError(f"WSK1 SHA-256 integrity failure in {path}")

    deltas: list[LayerDelta] = []
    for e in header["entries"]:
        dt = _STR_TO_DTYPE[e["dtype"]]
        v_raw = payload[e["v_offset"] : e["v_offset"] + e["v_nbytes"]]
        k_raw = payload[e["k_offset"] : e["k_offset"] + e["k_nbytes"]]
        v = _bytes_to_tensor(v_raw, tuple(e["v_shape"]), dt)
        k = _bytes_to_tensor(k_raw, tuple(e["k_shape"]), dt)
        deltas.append(LayerDelta(module_path=e["module_path"], v=v, k=k, gain=float(e["gain"])))

    return Patch(
        name=header["name"],
        deltas=tuple(deltas),
        model_id=header.get("model_id", "generic"),
        model_revision=header.get("model_revision", ""),
        description=header.get("description", ""),
        created_at=float(header.get("created_at", 0.0)),
        metadata=dict(header.get("metadata", {})),
    )
