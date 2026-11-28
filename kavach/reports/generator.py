"""Render an ``AssuranceReport`` (dict form) to a self-contained HTML page, and optionally PDF.

Evidence images referenced by findings are embedded as data URIs so the page works offline and
inside the signed bundle. PDF output needs WeasyPrint; without it the PDF is simply not produced.
"""
from __future__ import annotations

import base64
import html
import json
import os

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup

_ENV = Environment(loader=FileSystemLoader(os.path.join(os.path.dirname(__file__), "templates")),
                   autoescape=select_autoescape(["html"]))
_DETAIL_TYPES = {"sample", "inference_record"}


def _img(path: str, evidence_root: str | None) -> str | None:
    cands = [path]
    if evidence_root:
        cands.append(os.path.join(evidence_root, "evidence", os.path.basename(path)))
    for p in cands:
        if p and os.path.isfile(p) and p.lower().endswith(".png"):
            with open(p, "rb") as f:
                return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    return None


def _finding_html(f: dict, override: dict | None, interactive: bool, signoff_url: str, evidence_root) -> Markup:
    e = html.escape
    disp = override["decision"] if override else f["disposition"]
    metrics = {k: v for k, v in f["evidence"]["metrics"].items() if k not in ("files",)}
    mtxt = json.dumps(metrics, default=str)
    if len(mtxt) > 600:
        mtxt = mtxt[:600] + " …"
    imgs = "".join(f'<img alt="evidence {e(os.path.basename(p))}" src="{src}">'
                   for p in f["evidence"].get("related_assets", []) if (src := _img(p, evidence_root)))
    parts = [f'<div class="finding {disp}" id="{e(f["finding_id"])}">',
             f'<div><span class="pill {disp}">{disp}</span> <b>{e(f["title"])}</b></div>',
             f'<div>{e(f["reason"])}</div>',
             f'<div class="meta">{e(f["finding_id"])} · {e(f["category"])} · severity {e(f["severity"])} · '
             f'confidence {f["confidence"]:.2f} · asset {e(f["asset"]["type"])}:{e(f["asset"]["id"])} · '
             f'access {e(str(f.get("access_level") or "–"))} · method: {e(f["method"])}</div>',
             f'<div class="meta">evidence: {e(f["evidence"]["summary"])}</div>',
             f'<details><summary class="meta">metrics</summary><div class="mono">{e(mtxt)}</div></details>']
    if f.get("limitations"):
        parts.append(f'<div class="meta">limitations: {e(f["limitations"])}</div>')
    if imgs:
        parts.append(f'<div class="ev">{imgs}</div>')
    if override:
        parts.append(f'<div class="override">Analyst {e(override["analyst"])} ({override["kind"]}): '
                     f'{e(override["original_disposition"])} → {e(override["decision"])}: “{e(override["reason"])}” '
                     f'<span class="mono">[audit #{override["sequence"]}, key {e(override["key_id"])}]</span></div>')
    if interactive:
        opts = "".join(f"<option{' selected' if d == disp else ''}>{d}</option>" for d in ("ACCEPT", "REVIEW", "QUARANTINE"))
        parts.append(f'<form class="sign" method="post" action="{e(signoff_url)}">'
                     f'<input type="hidden" name="finding_id" value="{e(f["finding_id"])}">'
                     f'<select name="decision">{opts}</select><input name="analyst" placeholder="analyst" required>'
                     f'<input name="reason" placeholder="reason (required)" size="32" required>'
                     f'<button type="submit">Sign off / override</button></form>')
    parts.append("</div>")
    return Markup("".join(parts))


def render_html(report: dict, scorecard: dict | None = None, decisions: dict | None = None,
                evidence_root: str | None = None, interactive: bool = False, signoff_url: str = "") -> str:
    eff = decisions or {"overall": report["overall_disposition"], "decisions": [], "findings": {},
                        "chain_status": "not checked", "chain_problems": []}
    groups: dict = {}
    order = {"QUARANTINE": 0, "REVIEW": 1, "ACCEPT": 2}
    for f in sorted(report["findings"], key=lambda f: (order[f["disposition"]], f["finding_id"])):
        g = groups.setdefault(f["module"], {"main": [], "detail": []})
        (g["detail"] if f["asset"]["type"] in _DETAIL_TYPES else g["main"]).append(f)
    return _ENV.get_template("report.html").render(
        r=report, card=scorecard, eff=eff, groups=groups, interactive=interactive, signoff_url=signoff_url,
        finding=lambda f: _finding_html(f, eff["findings"].get(f["finding_id"]), interactive, signoff_url,
                                        evidence_root))


def render_pdf(html_path: str, pdf_path: str) -> bool:
    try:
        from weasyprint import HTML  # optional dependency
    except Exception:
        return False
    try:
        HTML(filename=html_path).write_pdf(pdf_path)
        return True
    except Exception:
        return False


class ReportGenerator:
    """Legacy API used by older callers: JSON / HTML from a schema report dict."""

    @staticmethod
    def generate_json_report(report_data):
        return json.dumps(report_data, indent=2, default=str)

    @staticmethod
    def generate_html_report(report_data):
        if isinstance(report_data, dict) and "report_id" in report_data and "findings" in report_data:
            return render_html(report_data)
        return "<html><body><p>No assurance report available. Run <code>kavach assess</code>.</p></body></html>"
