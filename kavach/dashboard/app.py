"""Local analyst dashboard over a directory of assessment runs (``kavach dashboard --runs-dir runs``).

* ``/``                      runs with their overall (effective) disposition and bundle status
* ``/run/<name>``            the assurance report, with sign-off / override forms
* ``POST /run/<name>/signoff``  records a signed ANALYST_DECISION in that run's audit chain
* ``/run/<name>/verify``     verifies the run's signed bundle and audit chain (JSON)
* ``/run/<name>/download/<file>``  report JSON / HTML / bundle

Offline, binds to 127.0.0.1 by default, no external assets. It never edits reports: decisions are
audit entries, and the page shows the effective disposition computed from the verified chain.
"""
from __future__ import annotations

import html
import json
import os

from flask import Flask, abort, redirect, request, send_from_directory

from kavach.provenance.keys import DEFAULT_KEY_DIR, SigningKey

DOWNLOADS = {"assurance_report.json": "report", "assurance_report.html": "report", "scorecard.md": "report",
             "bundle.zip": ""}


def _runs(runs_dir: str) -> list[str]:
    if not os.path.isdir(runs_dir):
        return []
    out = []
    for root, dirs, files in os.walk(runs_dir):
        if os.path.exists(os.path.join(root, "report", "assurance_report.json")):
            out.append(os.path.relpath(root, runs_dir).replace("\\", "/"))
            dirs[:] = []
    return sorted(out)


def create_app(runs_dir: str = "runs", key_dir: str | None = None) -> Flask:
    app = Flask(__name__, static_folder="static")
    runs_dir = os.path.abspath(runs_dir)
    state = {"key": None}

    def analyst_key() -> SigningKey:
        if state["key"] is None:
            state["key"] = SigningKey.load_or_create(key_dir or DEFAULT_KEY_DIR)
        return state["key"]

    def run_path(name: str) -> str:
        if name not in _runs(runs_dir):
            abort(404)
        return os.path.join(runs_dir, name)

    def load(name: str):
        d = run_path(name)
        with open(os.path.join(d, "report", "assurance_report.json"), encoding="utf-8") as f:
            rep = json.load(f)
        card = None
        cp = os.path.join(d, "report", "scorecard.json")
        if os.path.exists(cp):
            with open(cp, encoding="utf-8") as f:
                card = json.load(f)
        return d, rep, card

    def effective(d, rep):
        from kavach.governance.cli import _run_trust
        from kavach.governance.signoff import effective_dispositions
        t = _run_trust(d, [])
        t.add(analyst_key().public)
        return effective_dispositions(rep, os.path.join(d, "audit", "audit_chain.jsonl"), t)

    @app.get("/")
    def index():
        rows = []
        for name in _runs(runs_dir):
            d, rep, card = load(name)
            eff = effective(d, rep)
            sc = card["summary"] if card else None
            mods = " · ".join(f"{k.split('_')[0]} <span class='pill {v['disposition']}'>{v['disposition']}</span>"
                              for k, v in rep["module_summaries"].items())
            rows.append(
                f"<tr><td><a href='/run/{html.escape(name)}'>{html.escape(name)}</a><div class='muted mono'>"
                f"{html.escape(rep['report_id'])}</div></td><td><span class='pill {eff['overall']}'>{eff['overall']}</span>"
                f"{' <span class=muted>(override)</span>' if eff['overall'] != rep['overall_disposition'] else ''}</td>"
                f"<td>{mods}</td><td>{len(rep['findings'])}</td><td>{len(eff['decisions'])}</td>"
                f"<td>{'%d/%d' % (sc['detected'], sc['planted_scenarios']) if sc else '–'}</td>"
                f"<td>{html.escape(eff['chain_status'])}</td></tr>")
        body = ("<table><tr><th>run</th><th>overall</th><th>modules</th><th>findings</th><th>decisions</th>"
                "<th>scorecard</th><th>audit chain</th></tr>" + "".join(rows) + "</table>") if rows else (
            f"<p>No runs in <code>{html.escape(runs_dir)}</code>. Create one with <code>kavach lab assess "
            "--out-dir runs/lab</code> or <code>kavach assess --out-dir runs/&lt;name&gt; ...</code>.</p>")
        return _page("KAVACH-VISION runs", f"<h1>Assessment runs</h1><div class='card scroll'>{body}</div>")

    @app.get("/run/<path:name>")
    def show(name):
        from kavach.reports.generator import render_html
        d, rep, card = load(name)
        page = render_html(rep, card, effective(d, rep), evidence_root=d, interactive=True,
                           signoff_url=f"/run/{name}/signoff")
        nav = (f"<div style='max-width:1180px;margin:0 auto;padding:12px 16px 0;font:14px system-ui'>"
               f"<a href='/'>&larr; all runs</a> · <a href='/run/{html.escape(name)}/verify'>verify bundle &amp; chain</a> · "
               + " · ".join(f"<a href='/run/{html.escape(name)}/download/{f}'>{f}</a>" for f in DOWNLOADS
                            if os.path.exists(os.path.join(d, DOWNLOADS[f], f))) + "</div>")
        return page.replace("<main>", nav + "<main>", 1)

    @app.post("/run/<path:name>/signoff")
    def signoff(name):
        from kavach.audit.trail import AuditLogger
        from kavach.governance.run import rebundle, rewrite_html
        from kavach.governance.signoff import record_decision
        d, rep, card = load(name)
        f = request.form
        try:
            record_decision(AuditLogger(os.path.join(d, "audit"), key=analyst_key()), rep, f.get("analyst", ""),
                            f.get("decision", ""), f.get("reason", ""), f.get("finding_id") or None)
        except (KeyError, ValueError) as e:
            return _page("Decision rejected", f"<h1>Decision rejected</h1><p>{html.escape(str(e))}</p>"
                                              f"<p><a href='/run/{html.escape(name)}'>back</a></p>"), 400
        rewrite_html(d, rep, card, effective(d, rep))
        rebundle(d, analyst_key())
        anchor = f"#{f.get('finding_id')}" if f.get("finding_id") else ""
        return redirect(f"/run/{name}{anchor}", code=303)

    @app.get("/run/<path:name>/verify")
    def verify(name):
        from kavach.governance.bundle import verify_bundle
        d, rep, _ = load(name)
        b = os.path.join(d, "bundle.zip")
        res = {"bundle": verify_bundle(b) if os.path.exists(b) else "missing", "effective": effective(d, rep)}
        return app.response_class(json.dumps(res, indent=2), mimetype="application/json")

    @app.get("/run/<path:name>/download/<fname>")
    def download(name, fname):
        if fname not in DOWNLOADS:
            abort(404)
        d = run_path(name)
        return send_from_directory(os.path.join(d, DOWNLOADS[fname]) if DOWNLOADS[fname] else d, fname,
                                   as_attachment=fname != "assurance_report.html")

    return app


def _page(title: str, body: str) -> str:
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<link rel="stylesheet" href="/static/css/dashboard.css"></head>
<body><header class="bar"><img src="/static/img/logo.jpg" alt="" class="logo"><b>KAVACH-VISION</b>
<span class="muted">offline integrity assurance</span></header><main>{body}</main></body></html>"""


app = create_app(os.environ.get("KAVACH_RUNS_DIR", "runs"))  # for `flask --app kavach.dashboard.app run` / WSGI servers
