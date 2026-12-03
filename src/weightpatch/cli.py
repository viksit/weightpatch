"""CLI for inspecting, verifying, and managing `.wsk` weight patches (`wsk status|log|inspect|verify|revert`)."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from weightpatch.format import inspect_wsk, load_wsk
from weightpatch.store import PatchStore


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


def cmd_status(store_dir: Path, server_url: str | None) -> int:
    if server_url:
        with urllib.request.urlopen(server_url.rstrip("/") + "/v1/patches", timeout=5) as resp:
            print(resp.read().decode("utf-8").strip())
        return 0
    store = PatchStore(store_dir)
    rows = store.list_patches()
    if not rows:
        print(f"No .wsk patches in {store_dir}")
        return 0
    total_kb = sum(r["file_kb"] for r in rows)
    print(f"Store: {store_dir} | {len(rows)} patches | {total_kb:.2f} KB total")
    for r in rows:
        print(f"  - {r['name']} ({r['patch_id']}) | rank={r['rank']} | {r['file_kb']:.2f} KB | {r['model_id']}")
    return 0


def cmd_log(store_dir: Path, limit: int) -> int:
    store = PatchStore(store_dir)
    events = store.read_ledger(limit=limit)
    if not events:
        print(f"No ledger events in {store.ledger_path}")
        return 0
    for ev in events:
        action = ev.get("action", "?").upper()
        name = ev.get("name", "?")
        extra = f" | {ev.get('file_kb')} KB | {ev.get('reason', '')}" if action == "COMMIT" else ""
        print(f"[{action:6s}] {name}{extra}")
    return 0


def cmd_revert(name: str, store_dir: Path, server_url: str | None, delete_file: bool) -> int:
    if server_url:
        req = urllib.request.Request(server_url.rstrip("/") + f"/v1/patches/{name}", method="DELETE")
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(resp.read().decode("utf-8").strip())
        return 0
    store = PatchStore(store_dir)
    store.record_revert(name, delete_file=delete_file)
    print(f"Recorded revert for '{name}' in {store.ledger_path} (deleted_file={delete_file})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="wsk", description="Inspect, verify, and manage .wsk v1 weight patches.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Print JSON header and integrity check for a .wsk file.")
    p_ins.add_argument("path", type=Path)

    p_ver = sub.add_parser("verify", help="Verify SHA-256 payload integrity for one or more .wsk files.")
    p_ver.add_argument("paths", nargs="+", type=Path)

    p_st = sub.add_parser("status", help="Show patches in .weightpatch/ or query a live plugin server.")
    p_st.add_argument("--dir", dest="store_dir", type=Path, default=Path(".weightpatch"))
    p_st.add_argument("--server", dest="server_url", default=None)

    p_log = sub.add_parser("log", help="Show patch commit/revert history from .weightpatch/ledger.jsonl.")
    p_log.add_argument("--dir", dest="store_dir", type=Path, default=Path(".weightpatch"))
    p_log.add_argument("--limit", type=int, default=20)

    p_rev = sub.add_parser("revert", help="Revert a patch on a live server or record a revert in .weightpatch/.")
    p_rev.add_argument("name")
    p_rev.add_argument("--dir", dest="store_dir", type=Path, default=Path(".weightpatch"))
    p_rev.add_argument("--server", dest="server_url", default=None)
    p_rev.add_argument("--delete-file", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        return cmd_inspect(args.path)
    if args.cmd == "verify":
        return cmd_verify(args.paths)
    if args.cmd == "status":
        return cmd_status(args.store_dir, args.server_url)
    if args.cmd == "log":
        return cmd_log(args.store_dir, args.limit)
    if args.cmd == "revert":
        return cmd_revert(args.name, args.store_dir, args.server_url, args.delete_file)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
