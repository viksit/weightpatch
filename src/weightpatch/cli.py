"""CLI for inspecting and verifying .wsk v1 weight patch files (`wsk inspect`, `wsk verify`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from weightpatch.format import inspect_wsk, load_wsk


def cmd_inspect(path: Path) -> int:
    hdr = inspect_wsk(path)
    out = {
        "file": str(path),
        "format": hdr["format"],
        "name": hdr["name"],
        "patch_id": hdr["patch_id"],
        "model_id": hdr["model_id"],
        "description": hdr["description"],
        "file_kb": round(hdr["file_nbytes"] / 1024.0, 2),
        "payload_sha256": hdr["payload_sha256"],
        "layers": [
            {
                "module_path": e["module_path"],
                "dtype": e["dtype"],
                "shape": [e["v_shape"][0], e["k_shape"][0]],
                "rank": e["v_shape"][1],
                "gain": round(e["gain"], 6),
            }
            for e in hdr["entries"]
        ],
        "metadata": hdr.get("metadata", {}),
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_verify(paths: list[Path]) -> int:
    ok = True
    for p in paths:
        try:
            patch = load_wsk(p)
            print(f"OK   {p} | id={patch.fingerprint()} | rank={patch.total_rank} | {patch.size_bytes()/1024:.1f} KB")
        except Exception as err:
            print(f"FAIL {p} | {err}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="wsk", description="Inspect and verify .wsk v1 weight patches.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Print JSON header and integrity check for a .wsk file.")
    p_ins.add_argument("path", type=Path)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 payload integrity for one or more .wsk files.")
    p_ver.add_argument("paths", nargs="+", type=Path)

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        return cmd_inspect(args.path)
    if args.cmd == "verify":
        return cmd_verify(args.paths)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
