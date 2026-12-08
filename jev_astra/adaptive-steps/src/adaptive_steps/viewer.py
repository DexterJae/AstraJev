"""Local web page for browsing runs: results, step logs, images and attempt videos.

    python -m adaptive_steps.viewer --runs runs --port 8765

The server listens on 127.0.0.1 only. From another computer, forward the port:
    ssh -N -L 8765:127.0.0.1:8765 <user>@<server>
and open http://localhost:8765 there. It only reads files below ``--runs``.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def collect_runs(root: Path):
    """Every directory below ``root`` with a settings.json, newest first. Running runs have no summary yet."""
    runs = []
    for settings_path in root.glob("*/settings.json"):
        folder = settings_path.parent
        attempts = []
        for attempt_dir in sorted(folder.glob("attempt_*")):
            attempt = _read_json(attempt_dir / "attempt.json")
            if attempt is None:
                continue
            attempt["folder"] = attempt_dir.name
            attempt["files"] = sorted(p.name for p in attempt_dir.iterdir() if p.suffix in {".png", ".mp4"})
            attempt["video"] = _read_json(attempt_dir / "video.json")
            attempts.append(attempt)
        runs.append({"name": folder.name, "modified": settings_path.stat().st_mtime,
                     "settings": _read_json(settings_path) or {}, "summary": _read_json(folder / "summary.json"),
                     "usage": _read_json(folder / "usage.json"), "attempts": attempts})
    return sorted(runs, key=lambda run: run["modified"], reverse=True)


class Handler(BaseHTTPRequestHandler):
    root: Path = Path("runs")
    server_version = "adaptive-steps-viewer"

    def log_message(self, *args):
        pass

    def _send(self, body: bytes, content_type, status=HTTPStatus.OK, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            return self._send(PAGE.encode(), "text/html; charset=utf-8")
        if path == "/api/runs":
            return self._send(json.dumps(collect_runs(self.root)).encode(), "application/json")
        if path.startswith("/files/"):
            return self._file(path[len("/files/"):])
        self._send(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)

    def _file(self, relative):
        root = self.root.resolve()
        target = (root / relative).resolve()
        if root not in target.parents or not target.is_file() or target.suffix not in {".png", ".mp4"}:
            return self._send(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)
        size = target.stat().st_size
        start, end, status = 0, size - 1, HTTPStatus.OK
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if match and (match.group(1) or match.group(2)):      # browsers need ranges to seek in a video
            if match.group(1):
                start = int(match.group(1))
                end = min(int(match.group(2)), end) if match.group(2) else end
            else:
                start = max(0, size - int(match.group(2)))
            if start > end:
                return self._send(b"", "text/plain", HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                                  [("Content-Range", f"bytes */{size}")])
            status = HTTPStatus.PARTIAL_CONTENT
        with target.open("rb") as handle:
            handle.seek(start)
            body = handle.read(end - start + 1)
        extra = [("Accept-Ranges", "bytes")]
        if status == HTTPStatus.PARTIAL_CONTENT:
            extra.append(("Content-Range", f"bytes {start}-{end}/{size}"))
        self._send(body, mimetypes.guess_type(target.name)[0] or "application/octet-stream", status, extra)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="directory that holds the run folders")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not args.runs.is_dir():
        parser.error(f"{args.runs} is not a directory")
    Handler.root = args.runs
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Serving {args.runs.resolve()} at http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>adaptive-steps runs</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--line:#dfe3e8;--text:#1c2430;--muted:#637083;--accent:#0b6bcb;--ok:#177245;--bad:#b3261e;--soft:#eef2f6}
@media (prefers-color-scheme:dark){:root{--bg:#12161c;--panel:#1a2029;--line:#2c3542;--text:#e6eaf0;--muted:#93a0b2;--accent:#6cb2ff;--ok:#5fd39a;--bad:#ff8a80;--soft:#222a35}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;align-items:center;gap:12px;padding:12px 20px;border-bottom:1px solid var(--line);background:var(--panel);position:sticky;top:0;z-index:2}
header h1{font-size:16px;margin:0;flex:1}button{font:inherit;color:var(--text);background:var(--soft);border:1px solid var(--line);border-radius:6px;padding:5px 12px;cursor:pointer}
button:hover{border-color:var(--accent)}main{max-width:1280px;margin:0 auto;padding:20px}
h2{font-size:15px;margin:28px 0 10px}h3{font-size:14px;margin:0}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px 16px;margin-bottom:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;color:var(--muted);font-size:12px}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.pick{cursor:pointer}tr.pick:hover td{background:var(--soft)}tr.sel td{background:var(--soft);box-shadow:inset 3px 0 0 var(--accent)}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}.muted{color:var(--muted)}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 0}.chip{background:var(--soft);border-radius:999px;padding:2px 10px;font-size:12px}
.attempt-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px;margin-bottom:10px}
.grid{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:16px}@media (max-width:900px){.grid{grid-template-columns:1fr}}
video,img{max-width:100%;border-radius:6px;background:#000;display:block}
.steps{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:6px}.steps th{position:sticky;top:0;background:var(--panel)}
.steps tr.now td{background:var(--soft);box-shadow:inset 3px 0 0 var(--accent)}
.revision{border-left:3px solid var(--accent);padding:6px 12px;margin:0 0 14px 6px}
.speed{display:flex;gap:6px;align-items:center;margin-top:8px;font-size:12px}
details{margin-top:10px}summary{cursor:pointer;color:var(--muted)}.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin-top:10px}
figure{margin:0}figcaption{font-size:12px;color:var(--muted);margin-top:2px}
</style></head><body>
<header><h1>adaptive-steps runs</h1><span class="muted" id="status"></span><button id="reload">Reload</button></header>
<main><h2>All runs</h2><div class="panel scroll" id="runs"></div><div id="detail"></div></main>
<script>
const $ = (tag, attrs = {}, ...kids) => { const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === 'class') e.className = v; else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (v !== null && v !== undefined) e.setAttribute(k, v); }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined) e.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return e; };
const sizes = s => s ? `${s.coarse} / ${s.medium} / ${s.fine}` : '';
const fileUrl = (run, folder, name) => `/files/${encodeURIComponent(run)}/${encodeURIComponent(folder)}/${encodeURIComponent(name)}`;
const model = (name, effort) => name ? (effort ? `${name} (${effort})` : name) : '';
let runs = [], selected = null;

function outcome(run) {
  if (!run.summary) return $('span', {class: 'muted'}, 'running');
  return run.summary.success ? $('span', {class: 'ok'}, 'success') : $('span', {class: 'bad'}, 'failed');
}
function renderRuns() {
  const head = ['Run', 'Task', 'Selector', 'Reviser', 'Result', 'Attempts', 'Steps', 'Final step sizes (mm)', 'Selector calls', 'Wall time'];
  const rows = runs.map(run => { const s = run.settings, last = run.attempts[run.attempts.length - 1], u = run.usage || {};
    const steps = run.attempts.reduce((n, a) => n + a.steps.length, 0);
    return $('tr', {class: 'pick' + (run.name === selected ? ' sel' : ''), onclick: () => { selected = run.name; render(); }},
      $('td', {}, run.name), $('td', {}, s.env === 'toy' ? 'toy' : `${s.task}, seed ${s.seed}`),
      $('td', {}, model(s.selector_model, s.selector_reasoning_effort)), $('td', {}, model(s.reviser_model, s.reviser_reasoning_effort)),
      $('td', {}, outcome(run)), $('td', {class: 'num'}, `${run.attempts.length} / ${s.max_attempts}`), $('td', {class: 'num'}, steps),
      $('td', {}, last ? sizes(last.step_sizes_mm) : ''), $('td', {class: 'num'}, u.selector_calls ?? ''),
      $('td', {class: 'num'}, u.wall_seconds !== undefined ? `${Math.round(u.wall_seconds)} s` : '')); });
  document.getElementById('runs').replaceChildren(runs.length
    ? $('table', {}, $('thead', {}, $('tr', {}, head.map((h, i) => $('th', {class: [5, 6, 8, 9].includes(i) ? 'num' : ''}, h)))), $('tbody', {}, rows))
    : $('span', {class: 'muted'}, 'No runs found in this directory.'));
}
function attemptPanel(run, attempt) {
  const folder = attempt.folder, has = name => attempt.files.includes(name);
  const head = $('div', {class: 'attempt-head'}, $('h3', {}, `Attempt ${attempt.attempt}`),
    attempt.success ? $('span', {class: 'ok'}, 'success') : $('span', {class: 'bad'}, attempt.failure_reason || 'failed'),
    $('span', {class: 'muted'}, `step sizes ${sizes(attempt.step_sizes_mm)} mm · ${attempt.steps.length} steps`),
    attempt.detail ? $('span', {class: 'muted'}, attempt.detail) : null);
  const marks = attempt.video ? attempt.video.steps : [];
  const video = has('video.mp4') ? $('video', {controls: '', preload: 'metadata', src: fileUrl(run.name, folder, 'video.mp4')}) : null;
  const rows = attempt.steps.map((s, i) => { const d = s.tcp_delta_m.map(v => (v * 1000).toFixed(1)).join(', ');
    return $('tr', {class: video ? 'pick' : '', 'data-step': s.step, onclick: () => { if (video && marks[i]) { video.currentTime = marks[i].start_seconds + 0.01; video.play(); } }},
      $('td', {class: 'num'}, s.step), $('td', {}, s.label), $('td', {class: 'num'}, s.probability === null || s.probability === undefined ? '' : s.probability.toFixed(2)),
      $('td', {}, s.executed ? 'yes' : $('span', {class: 'bad'}, s.rejection || 'rejected')), $('td', {class: 'num'}, d),
      $('td', {}, s.after.gripper + (s.after.held ? ', holding' : '')), $('td', {class: 'num'}, Math.round(s.latency_ms))); });
  const table = $('div', {class: 'steps'}, $('table', {}, $('thead', {}, $('tr', {}, $('th', {class: 'num'}, 'Step'), $('th', {}, 'Chosen primitive'),
    $('th', {class: 'num'}, 'Probability'), $('th', {}, 'Executed'), $('th', {class: 'num'}, 'Measured move x, y, z (mm)'), $('th', {}, 'Gripper after'), $('th', {class: 'num'}, 'Latency (ms)'))), $('tbody', {}, rows)));
  let left;
  if (video) {
    video.addEventListener('timeupdate', () => { let current = -1; marks.forEach((m, i) => { if (video.currentTime >= m.start_seconds) current = i; });
      rows.forEach((r, i) => r.classList.toggle('now', i === current)); });
    const speed = $('div', {class: 'speed'}, 'Speed', [0.25, 0.5, 1, 2].map(v => $('button', {onclick: () => { video.playbackRate = v; }}, `${v}×`)),
      attempt.video && !attempt.video.replay_matches_log ? $('span', {class: 'bad'}, 'The replay used for this video differs from the logged run.') : $('span', {class: 'muted'}, 'Click a step to jump to it.'));
    left = $('div', {}, video, speed);
  } else left = $('div', {class: 'muted'}, run.settings.env === 'embodied' ? 'No video yet. Render it with: python -m adaptive_steps.video <run folder>' : 'The toy environment has no camera, so there is no video.');
  const shots = attempt.files.filter(n => n.endsWith('.png')).map(n => $('figure', {}, $('img', {loading: 'lazy', src: fileUrl(run.name, folder, n), alt: n}), $('figcaption', {}, n.replace('.png', '').replace('_', ' · '))));
  return $('div', {class: 'panel'}, head, $('div', {class: 'grid'}, left, table),
    shots.length ? $('details', {}, $('summary', {}, 'Camera images before and after the attempt'), $('div', {class: 'shots'}, shots)) : null);
}
function renderDetail() {
  const box = document.getElementById('detail'), run = runs.find(r => r.name === selected);
  if (!run) return box.replaceChildren();
  const s = run.settings, u = run.usage || {}, chip = t => $('span', {class: 'chip'}, t);
  const chips = [chip(`selector: ${model(s.selector_model, s.selector_reasoning_effort)}`), chip(`reviser: ${model(s.reviser_model, s.reviser_reasoning_effort)}`),
    chip(`cameras: ${s.cameras}`), chip(`up to ${s.max_attempts} attempts × ${s.max_steps} steps`),
    run.summary ? chip(`stopped: ${run.summary.stop_reason}`) : chip('still running'),
    u.selector_input_tokens !== undefined ? chip(`selector tokens: ${u.selector_input_tokens} in${u.selector_output_tokens !== undefined ? ` / ${u.selector_output_tokens} out` : ''}`) : null,
    u.reviser_input_tokens ? chip(`reviser tokens: ${u.reviser_input_tokens} in / ${u.reviser_output_tokens} out`) : null];
  const task = run.attempts[0] && run.attempts[0].final_state.task;
  const parts = [$('h2', {}, run.name), $('div', {class: 'panel'}, task ? $('div', {}, task) : null, $('div', {class: 'chips'}, chips))];
  const revisions = run.summary ? run.summary.revisions : [];
  for (const attempt of run.attempts) {
    parts.push(attemptPanel(run, attempt));
    const rev = revisions.find(r => r.after_attempt === attempt.attempt);
    if (rev) parts.push($('div', {class: 'revision'}, $('strong', {}, rev.error ? 'Revision failed: ' : `Reviser changed step sizes: ${sizes(rev.previous_step_sizes_mm)} → ${sizes(rev.step_sizes_mm)} mm`),
      $('div', {class: 'muted'}, rev.error || rev.diagnosis || '')));
  }
  box.replaceChildren(...parts);
}
function render() { renderRuns(); renderDetail(); }
async function load() {
  const status = document.getElementById('status');
  try { const response = await fetch('/api/runs'); if (!response.ok) throw new Error(response.status);
    runs = await response.json(); if (!runs.some(r => r.name === selected)) selected = runs.length ? runs[0].name : null;
    status.textContent = `${runs.length} runs · loaded ${new Date().toLocaleTimeString()}`; render();
  } catch (error) { status.textContent = 'Could not load the runs. Is the viewer still running on the server?'; }
}
document.getElementById('reload').addEventListener('click', load); load();
</script></body></html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
