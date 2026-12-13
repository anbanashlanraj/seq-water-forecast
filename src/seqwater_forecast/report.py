"""Render the static dashboard (docs/index.html) from results.json."""

from __future__ import annotations

import json
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[2] / "site" / "template.html"


def render(
    results_path: str | Path = "docs/results.json",
    out_path: str | Path = "docs/index.html",
    repo_url: str = "https://github.com/",
    template_path: str | Path = TEMPLATE,
) -> Path:
    results = json.loads(Path(results_path).read_text())
    payload = json.dumps(results, separators=(",", ":")).replace("</", "<\\/")
    html = Path(template_path).read_text()
    html = html.replace("__RESULTS_JSON__", payload).replace("__REPO_URL__", repo_url)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out
