"""Human-read-first CLI for `.wsk` weight patches (`wsk status|log|inspect|verify|revert`), with `--json` for agents."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

from weightpatch.format import inspect_wsk, load_wsk
from weightpatch.freehand import freehand_hooks_config, handle_freehand_hook
from weightpatch.store import PatchStore


def _budget_bar(pct: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round((clamped / 100.0) * width))
    bar = "█" * filled + "░" * (width - filled)
    health = "healthy" if clamped < 60 else ("caution" if clamped < 85 else "near limit")
    return f"[{bar}] {clamped:5.1f}% used ({health})"


def _short_layer(module_path: str) -> str:
    parts = module_path.split(".")
    for i, part in enumerate(parts):
        if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"L{parts[i + 1]}"
    return parts[-1]


def cmd_inspect(path: Path, as_json: bool) -> int:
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
    if as_json:
        print(json.dumps(out, indent=2))
        return 0
    layers_str = ", ".join(f"{_short_layer(l['module_path'])} (r={l['rank']})" for l in out["layers"])
    print(f"Patch:   {out['name']}  ({out['file_kb']:.1f} KB · verified SHA-256)")
    print(f"Model:   {out['model_id']}")
    print(f"Targets: {layers_str}")
    if out["description"]:
        print(f"Why:     {out['description']}")
    print(f"ID:      {out['patch_id']}")
    return 0


def cmd_verify(paths: list[Path]) -> int:
    ok = True
    for p in paths:
        try:
            patch = load_wsk(p)
            print(f"✓ {p.name:<28s} {patch.size_bytes()/1024:5.1f} KB · rank {patch.total_rank} · id {patch.fingerprint()}")
        except Exception as err:
            print(f"✗ {p.name:<28s} {err}", file=sys.stderr)
            ok = False
    return 0 if ok else 1


def cmd_status(store_dir: Path, server_url: str | None, as_json: bool) -> int:
    if server_url:
        with urllib.request.urlopen(server_url.rstrip("/") + "/v1/patches", timeout=5) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        if as_json:
            print(json.dumps(st, indent=2))
            return 0
        active = st.get("active_patches", [])
        total_kb = sum(float(p.get("kb", 0.0)) for p in active)
        model_id = st.get("model_id") or "local model"
        pct = float(st.get("norm_budget_pct", 0.0))
        print(f"weightpatch · {model_id} (live)")
        print(f"Safety budget:  {_budget_bar(pct)}")
        if not active:
            print("Active patches: none (model is running pristine weights)")
            return 0
        print(f"Active patches: {len(active)} live · {total_kb:.1f} KB total · 0 extra prompt tokens\n")
        for p in active:
            desc = f" · {p['description']}" if p.get("description") else ""
            print(f"  ● {p['name']:<20s} {p['kb']:5.1f} KB · rank {p['rank']}{desc}")
        print("\nRun `wsk revert <name>` to undo any patch bit-exactly.")
        return 0

    store = PatchStore(store_dir)
    rows = store.list_patches()
    if as_json:
        print(json.dumps({"store": str(store_dir), "patches": rows}, indent=2))
        return 0
    if not rows:
        print(f"No weight patches saved in {store_dir} yet.")
        return 0
    total_kb = sum(r["file_kb"] for r in rows)
    print(f"weightpatch · {store_dir} ({len(rows)} saved · {total_kb:.1f} KB total)\n")
    for r in rows:
        layers = ",".join(_short_layer(x) for x in r["layers"])
        desc = f" · {r['description']}" if r["description"] else ""
        print(f"  ● {r['name']:<20s} {r['file_kb']:5.1f} KB · {layers}{desc}")
    return 0


def cmd_log(store_dir: Path, limit: int, as_json: bool) -> int:
    store = PatchStore(store_dir)
    events = store.read_ledger(limit=limit)
    if as_json:
        print(json.dumps(events, indent=2))
        return 0
    if not events:
        print(f"No patch history in {store.ledger_path} yet.")
        return 0
    print(f"Patch history ({store.ledger_path}):")
    for ev in events:
        action = ev.get("action", "")
        name = ev.get("name", "?")
        if action == "commit":
            reason = f" · {ev.get('reason')}" if ev.get("reason") else ""
            print(f"  + {name:<20s} {ev.get('file_kb', 0.0):5.1f} KB{reason}")
        else:
            print(f"  - {name:<20s} reverted")
    return 0


def cmd_revert(name: str, store_dir: Path, server_url: str | None, delete_file: bool, as_json: bool) -> int:
    if server_url:
        req = urllib.request.Request(server_url.rstrip("/") + f"/v1/patches/{name}", method="DELETE")
        with urllib.request.urlopen(req, timeout=5) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        if as_json:
            print(json.dumps(res, indent=2))
            return 0
        print(f"✓ Reverted `{name}` — live weights restored bit-exactly (0-bit drift).")
        return 0
    store = PatchStore(store_dir)
    store.record_revert(name, delete_file=delete_file)
    if as_json:
        print(json.dumps({"reverted": name, "deleted_file": delete_file}))
        return 0
    suffix = " and removed .wsk file" if delete_file else ""
    print(f"✓ Reverted `{name}` in {store.ledger_path}{suffix}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="wsk", description="Inspect, verify, and manage .wsk weight patches.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Show readable details and SHA-256 check for a .wsk file.")
    p_ins.add_argument("path", type=Path)
    p_ins.add_argument("--json", action="store_true", dest="as_json")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 integrity for one or more .wsk files.")
    p_ver.add_argument("paths", nargs="+", type=Path)

    p_st = sub.add_parser("status", help="Show active patches and safety budget.")
    p_st.add_argument("--dir", dest="store_dir", type=Path, default=Path(".weightpatch"))
    p_st.add_argument("--server", dest="server_url", default=None)
    p_st.add_argument("--json", action="store_true", dest="as_json")

    p_log = sub.add_parser("log", help="Show commit/revert history from .weightpatch/ledger.jsonl.")
    p_log.add_argument("--dir", dest="store_dir", type=Path, default=Path(".weightpatch"))
    p_log.add_argument("--limit", type=int, default=20)
    p_log.add_argument("--json", action="store_true", dest="as_json")

    p_rev = sub.add_parser("revert", help="Undo a patch bit-exactly.")
    p_rev.add_argument("name")
    p_rev.add_argument("--dir", dest="store_dir", type=Path, default=Path(".weightpatch"))
    p_rev.add_argument("--server", dest="server_url", default=None)
    p_rev.add_argument("--delete-file", action="store_true")
    p_rev.add_argument("--json", action="store_true", dest="as_json")

    p_fh = sub.add_parser("freehand-hook", help="Handle a Microsoft FreeHand JSON lifecycle hook from stdin.")
    p_fh.add_argument("--server", dest="server_url", default="http://127.0.0.1:8088")
    p_fh.add_argument("--state", dest="state_path", type=Path, default=None)
    p_fh.add_argument("--loop-threshold", type=int, default=2)

    p_fc = sub.add_parser("freehand-config", help="Print the ~/.freehand/config.json hooks snippet.")
    p_fc.add_argument("--server", dest="server_url", default="http://127.0.0.1:8088")
    p_fc.add_argument("--loop-threshold", type=int, default=2)

    args = ap.parse_args(argv)
    if args.cmd == "inspect":
        return cmd_inspect(args.path, args.as_json)
    if args.cmd == "verify":
        return cmd_verify(args.paths)
    if args.cmd == "status":
        return cmd_status(args.store_dir, args.server_url, args.as_json)
    if args.cmd == "log":
        return cmd_log(args.store_dir, args.limit, args.as_json)
    if args.cmd == "revert":
        return cmd_revert(args.name, args.store_dir, args.server_url, args.delete_file, args.as_json)
    if args.cmd == "freehand-hook":
        raw = sys.stdin.read().strip()
        event = json.loads(raw) if raw else {}
        res = handle_freehand_hook(
            event,
            server_url=args.server_url,
            state_path=args.state_path,
            loop_threshold=args.loop_threshold,
        )
        print(json.dumps(res))
        return 0
    if args.cmd == "freehand-config":
        print(json.dumps(freehand_hooks_config(args.server_url, loop_threshold=args.loop_threshold), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
