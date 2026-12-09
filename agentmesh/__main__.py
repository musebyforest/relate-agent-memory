"""python -m agentmesh <command>

Commands: demo | serve-mcp | serve-web | seed | audit | stats
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def _svc(db: str | None = None):
    from .memory import MemoryService
    from .store import RelateStore
    path = db or os.environ.get("AGENTMESH_DB")
    store = RelateStore(path) if path else RelateStore()
    return MemoryService(store), store


def main() -> int:
    p = argparse.ArgumentParser(prog="agentmesh")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demo", help="run the scripted Apollo demo")

    mcp_p = sub.add_parser("serve-mcp", help="run the MCP server (stdio or --http PORT)")
    mcp_p.add_argument("--http", type=int, default=None, metavar="PORT")

    web_p = sub.add_parser("serve-web", help="run the FastAPI web demo on :8000")
    web_p.add_argument("--port", type=int, default=8000)

    seed_p = sub.add_parser("seed", help="seed the store (default data/agentmesh.rl)")
    seed_p.add_argument("path", nargs="?", default=None)

    for name in ("audit", "stats"):
        sp = sub.add_parser(name)
        sp.add_argument("--db", default=None)

    args = p.parse_args()

    if args.cmd == "demo":
        from .demo import main as demo_main
        return demo_main()
    if args.cmd == "serve-mcp":
        from .server import main as server_main
        sys.argv = ["agentmesh.server"] + (["--http", str(args.http)] if args.http else [])
        return server_main()
    if args.cmd == "serve-web":
        import uvicorn
        from .web import app
        uvicorn.run(app, host="0.0.0.0", port=args.port)
        return 0
    if args.cmd == "seed":
        from .seed import seed
        info = seed(args.path)
        print(json.dumps({"memories": len(info["memory_ids"]),
                          "store": args.path or "default"}, indent=2))
        return 0
    if args.cmd == "audit":
        svc, store = _svc(args.db)
        print(json.dumps(svc.audit_conflicts(), indent=2, default=str))
        store.close()
        return 0
    if args.cmd == "stats":
        svc, store = _svc(args.db)
        print(json.dumps(svc.graph_stats(), indent=2, default=str))
        store.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
