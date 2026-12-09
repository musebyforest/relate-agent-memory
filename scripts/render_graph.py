"""Render a static SVG of the seeded graph to assets/graph.svg.

Layout is deterministic: nodes are grouped into columns by label and stacked
in creation order. Run: python scripts/render_graph.py [db-path]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentmesh.store import RelateStore  # noqa: E402

DB = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "demo.rl")
OUT = ROOT / "assets" / "graph.svg"

COLORS = {
    "Agent": "#58a6ff", "Memory": "#3fb950", "Entity": "#d29922",
    "Session": "#bc8cff", "Source": "#f778ba", "ToolCall": "#ff7b72",
    "Repair": "#79c0ff",
}
ORDER = ["Agent", "Session", "Memory", "Entity", "Source", "ToolCall", "Repair"]

COL_W = 190
ROW_H = 46
MARGIN = 40


def esc(s: str) -> str:
    return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main() -> None:
    store = RelateStore(DB)
    nodes = store.execute(
        "MATCH (n) RETURN n.id AS key, labels(n) AS labels, properties(n) AS props "
        "ORDER BY n.created_at")
    edges = store.execute(
        "MATCH (a)-[r]->(b) RETURN a.id AS source, b.id AS target, type(r) AS type")

    by_label: dict[str, list] = {}
    for n in nodes:
        n["label"] = (n.get("labels") or ["?"])[0]
        by_label.setdefault(n["label"], []).append(n)

    pos = {}
    max_rows = 1
    for label in ORDER:
        members = by_label.get(label, [])
        max_rows = max(max_rows, len(members))
        for j, n in enumerate(members):
            pos[n["key"]] = (MARGIN + ORDER.index(label) * COL_W,
                             MARGIN + j * ROW_H + 20)
    # any labels not in ORDER go in an extra column
    extra = [l for l in by_label if l not in ORDER]
    for k, label in enumerate(extra):
        col = len(ORDER) + k
        for j, n in enumerate(by_label[label]):
            pos[n["key"]] = (MARGIN + col * COL_W, MARGIN + j * ROW_H + 20)
        max_rows = max(max_rows, len(by_label[label]))

    width = MARGIN * 2 + (len(ORDER) + len(extra)) * COL_W
    height = MARGIN * 2 + max_rows * ROW_H + 40

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'font-family="monospace" font-size="11">',
        f'<rect width="{width}" height="{height}" fill="#0d1117"/>',
    ]
    for e in edges:
        if e["source"] not in pos or e["target"] not in pos:
            continue
        x1, y1 = pos[e["source"]]
        x2, y2 = pos[e["target"]]
        parts.append(
            f'<line x1="{x1+34}" y1="{y1}" x2="{x2-34}" y2="{y2}" '
            f'stroke="#30363d" stroke-width="1"/>')
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        parts.append(
            f'<text x="{mx}" y="{my-3}" fill="#8b949e" font-size="8" '
            f'text-anchor="middle">{esc(e["type"])}</text>')

    for n in nodes:
        x, y = pos[n["key"]]
        label = n["label"]
        color = COLORS.get(label, "#8b949e")
        props = n.get("props") or {}
        text = props.get("name") or props.get("text") or props.get("id") or ""
        if len(text) > 24:
            text = text[:22] + "…"
        status = props.get("status")
        dash = ' stroke-dasharray="4 3"' if status == "superseded" else ""
        parts.append(
            f'<g><rect x="{x-34}" y="{y-13}" width="68" height="26" rx="6" '
            f'fill="#161b22" stroke="{color}" stroke-width="1.5"{dash}/>'
            f'<text x="{x}" y="{y+4}" fill="{color}" text-anchor="middle">'
            f'{esc(text)}</text></g>')

    # column headers
    for i, label in enumerate(ORDER + extra):
        x = MARGIN + i * COL_W
        parts.append(
            f'<text x="{x+34}" y="{MARGIN-12}" fill="#e6edf3" '
            f'font-size="12" font-weight="bold" text-anchor="middle">'
            f'{esc(label)} ({len(by_label.get(label, []))})</text>')

    parts.append("</svg>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts))
    store.close()
    print(f"wrote {OUT} ({len(nodes)} nodes, {len(edges)} edges)")


if __name__ == "__main__":
    main()
