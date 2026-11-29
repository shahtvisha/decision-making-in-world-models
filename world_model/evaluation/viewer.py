"""Self-contained HTML viewers for inspection traces (no external dependencies or network access).

`viewer_payload` is the only path from a trace to the page: it selects and
rounds values from the trace, and the page's JavaScript only displays them,
with no recomputation. `tests/unit/test_inspection.py` checks the payload
against the trace.

The page keeps two panels separate:
  * agent side: the observation, the plan, and the model's own predictions. Everything here is
    computed from the agent's inputs.
  * privileged debugging: simulator state, oracle values, true counterfactual futures. None of
    this is available to the agent.
Frames are actual simulator observations. Latent predictions appear only as numbers.
"""

from __future__ import annotations

import base64
import html
import json
from typing import Any

import numpy as np

from world_model.evaluation.inspection import TRACKED

ACTION_NAMES = {0: "left", 1: "right", 2: "forward"}
MAX_SCATTER_POINTS = 1000
ROLLOUT_KEYS = ("actions", "true_poses", "true_rewards", "valid", "feature_mse", "copy_mse", "cosine_distance",
                "p_terminate_predicted", "p_terminate_true_latent", "value_predicted", "value_true_latent",
                "v_star_true", "nearest_pose", "nearest_distance", "true_distance")


def _round(value: Any) -> Any:
    """Six significant digits, recursively. Display only; trace.npz keeps full precision."""
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_round(v) for v in np.asarray(value).tolist()] if isinstance(value, np.ndarray) else [
            _round(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if not np.isfinite(value) else float(f"{float(value):.6g}")
    return value


def scatter_indices(num_candidates: int, keep: list[int], max_points: int = MAX_SCATTER_POINTS) -> np.ndarray:
    """Candidates drawn in the score scatter: all of them, or a fixed random subset plus the tracked ones."""
    if num_candidates <= max_points:
        return np.arange(num_candidates)
    subset = np.random.default_rng(0).choice(num_candidates, size=max_points, replace=False)
    return np.unique(np.concatenate([subset, np.asarray(keep, dtype=int)]))


def viewer_payload(trace: dict[str, Any], meta: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    steps_out = []
    for s in trace["steps"]:
        shown = scatter_indices(len(s["j_model"]), list(s["indices"].values()))
        steps_out.append({
            "pose": s["pose"], "pose_index": s["pose_index"], "action": s["action"], "metrics": s["metrics"],
            "v_model": s["v_model"], "v_sim_latent": s["v_sim_latent"], "q_star": s["q_star"], "v_star": s["v_star"],
            "indices": s["indices"],
            "sequence_values": {name: {"j_model": s["j_model"][i], "j_sim_latent": s["j_sim_latent"][i],
                                       "g_sim": s["g_sim"][i], "actions": s["candidates"][i]}
                                for name, i in s["indices"].items()},
            "tracked": {name: {k: s["tracked"][name][k] for k in ROLLOUT_KEYS} for name in TRACKED},
            "scatter": {"index": shown, "j_model": s["j_model"][shown], "g_sim": s["g_sim"][shown],
                        "j_sim_latent": s["j_sim_latent"][shown], "total": len(s["j_model"])},
        })
    frames = {int(p): {"shape": list(f.shape), "rgb": base64.b64encode(np.ascontiguousarray(f).tobytes()).decode()}
              for p, f in trace["frames"].items()}
    xs = [int(k.split(",")[0]) for k in trace["layout"]]
    ys = [int(k.split(",")[1]) for k in trace["layout"]]
    return _round({
        "env_seed": trace["env_seed"], "horizon": trace["horizon"], "success": trace["success"],
        "length": trace["length"], "return": trace["return"], "truncated": trace["truncated"],
        "observation_mode": manifest["observation_mode"], "model": manifest["model"],
        "categories": meta["categories"], "markers": meta["markers"], "checks": meta["checks"],
        "all_checks_passed": meta["all_checks_passed"], "error_threshold": manifest["error_threshold"],
        "layout": {"width": max(xs) + 1, "height": max(ys) + 1, "cells": trace["layout"], "goal": trace["goal"]},
        "poses": {int(p): trace["poses"][int(p)] for p in trace["frames"]}, "frames": frames,
        "action_names": ACTION_NAMES, "steps": steps_out,
    })


def _embed(payload: dict[str, Any]) -> str:
    # "</" would end the <script> element early.
    return json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")


STYLE = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;--text-secondary:#666666;
--grid:#e4e4e4;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;--priv:#fff7ea;
--priv-border:#d28e05;--critical:#d03b3c;--good:#008a17;--wall:#8c8c8c;--floor:#fafafa;--goal:#00b894}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;--priv:#2a2416;--priv-border:#d28e05;
--critical:#eb6263;--good:#0aac23;--wall:#5a5a5a;--floor:#262626;--goal:#00a888}}
body{margin:0;font:13px/1.45 system-ui,-apple-system,sans-serif}
.viz-root{background:var(--surface-1);color:var(--text-primary);padding:16px 20px;min-height:100vh;box-sizing:border-box}
h1{font-size:18px;margin:0 0 4px} h2{font-size:14px;margin:12px 0 6px} h3{font-size:13px;margin:10px 0 4px}
.muted{color:var(--text-secondary)} .row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
.panel{border:1px solid var(--grid);border-radius:8px;padding:10px 12px;background:var(--surface-2);flex:1;min-width:360px}
.priv{background:var(--priv);border:2px dashed var(--priv-border)}
.priv>h2:first-child::before{content:"PRIVILEGED · ";color:var(--priv-border)}
table{border-collapse:collapse;font-variant-numeric:tabular-nums} td,th{padding:2px 8px;text-align:right;border-bottom:1px solid var(--grid)}
th{color:var(--text-secondary);font-weight:500} td:first-child,th:first-child{text-align:left}
canvas{image-rendering:pixelated;border:1px solid var(--grid);border-radius:4px}
.bad{color:var(--critical);font-weight:600} .ok{color:var(--good);font-weight:600}
.timeline{display:flex;gap:2px;margin:6px 0;flex-wrap:wrap} .tick{width:14px;height:22px;border-radius:3px;cursor:pointer;
position:relative;font-size:9px;text-align:center;line-height:22px;color:var(--surface-1)} .tick.cur{outline:2px solid var(--text-primary)}
.badge{display:inline-block;padding:0 6px;border-radius:9px;border:1px solid var(--grid);margin-right:4px;cursor:pointer}
button{font:inherit;padding:2px 10px} .film{display:flex;gap:6px;flex-wrap:wrap} .film figure{margin:0;font-size:11px}
.legend span{display:inline-flex;align-items:center;gap:4px;margin-right:12px}
.sw{width:12px;height:12px;border-radius:2px;display:inline-block}
"""

SCRIPT = r"""
const D = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
const AN = a => D.action_names[a] ?? a;
const f = (x, d=4) => x === null || x === undefined ? 'n/a' : (typeof x === 'number' ? x.toFixed(d) : x);
const ATTR = {optimal: 'var(--grid)', dynamics: 'var(--series-2)', not_dynamics: 'var(--series-1)'};
let t = 0, track = 'selected';

function drawFrame(canvas, pose, scale) {
  const fr = D.frames[pose]; const [h, w] = fr.shape;
  canvas.width = w; canvas.height = h; canvas.style.width = (w*scale)+'px'; canvas.style.height = (h*scale)+'px';
  const bytes = Uint8Array.from(atob(fr.rgb), c => c.charCodeAt(0));
  const img = canvas.getContext('2d').createImageData(w, h);
  for (let i = 0; i < w*h; i++) { img.data.set(bytes.subarray(3*i, 3*i+3), 4*i); img.data[4*i+3] = 255; }
  canvas.getContext('2d').putImageData(img, 0, 0);
}
function css(name) { return getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(name).trim(); }

function drawMap(s) {
  const c = $('map'), L = D.layout, cs = 28; c.width = L.width*cs; c.height = L.height*cs;
  const g = c.getContext('2d');
  for (const [k, kind] of Object.entries(L.cells)) {
    const [x, y] = k.split(',').map(Number);
    g.fillStyle = kind === 'wall' ? css('--wall') : kind === 'goal' ? css('--goal') : css('--floor');
    g.fillRect(x*cs+1, y*cs+1, cs-2, cs-2);
  }
  const centre = p => [p[0]*cs+cs/2, p[1]*cs+cs/2];
  // Only steps executed before the (true) episode end are drawn; later entries are padding.
  const path = (poses, valid, colour, dash, off) => {
    g.strokeStyle = colour; g.lineWidth = 2.5; g.setLineDash(dash); g.beginPath();
    let [x0, y0] = centre(s.pose); g.moveTo(x0+off, y0+off);
    poses.forEach((p, k) => { if (valid[k]) { const [x, y] = centre(D.poses[p]); g.lineTo(x+off, y+off); } });
    g.stroke(); g.setLineDash([]);
  };
  path(s.tracked.oracle_best.true_poses, s.tracked.oracle_best.valid, css('--series-3'), [6, 4], -3);
  path(s.tracked.selected.nearest_pose, s.tracked.selected.valid, css('--series-4'), [2, 3], 3);
  path(s.tracked.selected.true_poses, s.tracked.selected.valid, css('--series-2'), [], 0);
  const [x, y] = centre(s.pose), dir = [[1,0],[0,1],[-1,0],[0,-1]][s.pose[2]];
  g.fillStyle = css('--critical'); g.beginPath();
  g.moveTo(x+dir[0]*11, y+dir[1]*11); g.lineTo(x-dir[1]*8-dir[0]*7, y+dir[0]*8-dir[1]*7);
  g.lineTo(x+dir[1]*8-dir[0]*7, y-dir[0]*8-dir[1]*7); g.fill();
}

function drawScatter(s) {
  const W = 360, H = 260, P = 40, sc = s.scatter, svg = $('scatter');
  const xs = sc.g_sim, ys = sc.j_model;
  const lo = Math.min(...xs, ...ys), hi = Math.max(...xs, ...ys), pad = (hi-lo)*0.05 || 0.01;
  const X = v => P + (v-lo+pad)/(hi-lo+2*pad)*(W-P-10), Y = v => H-P - (v-lo+pad)/(hi-lo+2*pad)*(H-P-10);
  let out = `<line x1="${X(lo-pad)}" y1="${Y(lo-pad)}" x2="${X(hi+pad)}" y2="${Y(hi+pad)}" stroke="var(--grid)" stroke-width="1.5"/>`;
  out += `<text x="${W/2}" y="${H-8}" text-anchor="middle" fill="var(--text-secondary)">G_sim(c): true return + γ^H V*</text>`;
  out += `<text x="12" y="${H/2}" transform="rotate(-90 12 ${H/2})" text-anchor="middle" fill="var(--text-secondary)">J_model(c)</text>`;
  for (const v of [lo, (lo+hi)/2, hi]) {
    out += `<text x="${X(v)}" y="${H-P+14}" text-anchor="middle" font-size="10" fill="var(--text-secondary)">${v.toFixed(3)}</text>`;
    out += `<text x="${P-4}" y="${Y(v)+3}" text-anchor="end" font-size="10" fill="var(--text-secondary)">${v.toFixed(3)}</text>`;
  }
  const special = {[s.indices.selected]: 'selected', [s.indices.oracle_best]: 'oracle_best'};
  for (let i = 0; i < xs.length; i++) {
    if (special[sc.index[i]]) continue;
    out += `<circle cx="${X(xs[i])}" cy="${Y(ys[i])}" r="2.5" fill="var(--series-1)" fill-opacity="0.35"><title>candidate ${sc.index[i]}: J_model ${f(ys[i])}, G_sim ${f(xs[i])}</title></circle>`;
  }
  for (const [name, colour] of [['oracle_best', '--series-3'], ['selected', '--series-2']]) {
    const v = s.sequence_values[name];
    out += `<circle cx="${X(v.g_sim)}" cy="${Y(v.j_model)}" r="6" fill="var(${colour})" stroke="var(--surface-2)" stroke-width="2"><title>${name} ${v.actions.map(AN).join(' ')}: J_model ${f(v.j_model)}, G_sim ${f(v.g_sim)}</title></circle>`;
  }
  svg.innerHTML = out;
  $('scatter-note').textContent = sc.index.length < sc.total
    ? `${sc.index.length} of ${sc.total} candidates shown (fixed random subset + highlighted); trace.npz has all.`
    : `all ${sc.total} candidates shown.`;
}

function rows(headers, data) {
  return '<table><tr>' + headers.map(h => `<th>${h}</th>`).join('') + '</tr>' +
    data.map(r => '<tr>' + r.map(c => `<td>${c}</td>`).join('') + '</tr>').join('') + '</table>';
}

function render() {
  const s = D.steps[t], m = s.metrics, sel = s.tracked.selected, next = D.steps[t+1];
  $('slider').value = t; $('stepno').textContent = `step ${t} / ${D.steps.length-1}`;
  document.querySelectorAll('.tick').forEach((e, i) => e.classList.toggle('cur', i === t));
  drawFrame($('obs'), s.pose_index, 4);
  $('action').textContent = AN(s.action);
  $('plan').innerHTML = `selected sequence c*: <b>${sel.actions.map(AN).join(' → ')}</b>, J_model(c*) = ${f(s.sequence_values.selected.j_model)}`;
  $('fav').innerHTML = rows(['first action a', 'V_model(a) = max J_model over c with c₀=a'],
    s.v_model.map((v, a) => [AN(a) + (a === s.action ? ' (executed)' : ''), f(v)]));
  $('pred').innerHTML = rows(['k', 'action', 'p(terminate) predicted', 'V̂(ẑ_k)'],
    sel.actions.map((a, k) => [k+1, AN(a), f(sel.p_terminate_predicted[k], 3), f(sel.value_predicted[k])]));
  const err = sel.feature_mse[0], flag = err > D.error_threshold.value;
  $('realized').innerHTML = `one-step feature MSE of the executed action: <b class="${flag ? 'bad' : ''}">${f(err)}</b>
    (copy baseline at this transition ${f(sel.copy_mse[0])}; significance threshold ${f(D.error_threshold.value)})`;
  if (next) drawFrame($('nextobs'), next.pose_index, 4); else { $('nextobs').width = 0; }
  $('nextcap').textContent = next ? 'next observation o_{t+1} (actual)' : (D.success ? 'episode ended: goal reached' : 'episode ended');
  // privileged
  drawMap(s);
  const opt = s.q_star.map((q, a) => q >= s.v_star - 1e-9 ? AN(a) : null).filter(Boolean).join(', ');
  $('oracle').innerHTML = rows(['action', 'Q*(s,a)', 'V_sim_latent(a)'], s.q_star.map((q, a) => [AN(a) + (a === s.action ? ' (executed)' : ''), f(q), f(s.v_sim_latent[a])]))
    + `<p>V*(s) = ${f(s.v_star)}; oracle-optimal: <b>${opt}</b>; regret ${f(m.regret)}; action gap ${f(m.action_gap)};
       attribution: <b>${D.markers.attribution[t]}</b>; goal visible ${m.goal_visible}, goal seen ${m.goal_seen}, info sufficient ${m.info_sufficient}</p>`;
  $('seqvals').innerHTML = rows(['sequence', 'actions', 'J_model', 'J_sim_latent', 'G_sim'],
    Object.entries(s.sequence_values).map(([n, v]) => [n, v.actions.map(AN).join(' '), f(v.j_model), f(v.j_sim_latent), f(v.g_sim)]))
    + `<p>exploitation gap J_model(c*) − J_sim_latent(c*) = <b>${f(m.exploitation_gap)}</b>;
       oracle overestimate J_model(c*) − G_sim(c*) = <b>${f(D.markers.oracle_overestimate[t])}</b></p>`;
  const r = s.tracked[track]; let film = '';
  r.true_poses.forEach((p, k) => {
    film += `<figure><canvas id="film${k}"></canvas><figcaption>k=${k+1} ${AN(r.actions[k])}${r.valid[k] ? '' : ' (after end)'}<br>
      MSE ${f(r.feature_mse[k], 3)} / copy ${f(r.copy_mse[k], 3)}<br>p̂ ${f(r.p_terminate_predicted[k], 2)} · r ${f(r.true_rewards[k], 2)}<br>
      V̂(ẑ) ${f(r.value_predicted[k], 3)} V̂(z) ${f(r.value_true_latent[k], 3)}<br>V* ${f(r.v_star_true[k], 3)}</figcaption></figure>`;
  });
  $('film').innerHTML = film; r.true_poses.forEach((p, k) => drawFrame($('film'+k), p, 2));
  drawScatter(s);
}

function init() {
  $('title').textContent = `env seed ${D.env_seed} · H=${D.horizon} · ${D.observation_mode} · ${D.success ? 'success' : 'failure'} in ${D.length} steps`;
  $('model').textContent = D.model;
  $('cats').textContent = 'selected as: ' + D.categories.join(', ');
  $('checks').innerHTML = (D.all_checks_passed ? '<span class="ok">all consistency checks passed</span>' : '<span class="bad">CONSISTENCY CHECKS FAILED — do not interpret this trace</span>')
    + rows(['check', 'passed', 'detail'], D.checks.map(c => [c.name, c.passed ? '✓' : '<span class="bad">✗</span>', c.detail]));
  const M = D.markers, marks = [['P', 'first significant prediction error', M.first_significant_prediction_error],
    ['O', 'first disagreement with the oracle', M.first_oracle_disagreement],
    ['E', 'first overestimated selected sequence (> action gap)', M.first_overestimated_selection],
    ['D', 'first suboptimal step attributable to dynamics', M.first_dynamics_caused_suboptimal]];
  $('markers').innerHTML = marks.map(([k, n, v]) => `<span class="badge" data-t="${v ?? ''}">${k}: ${n} — ${v === null ? 'none' : 'step ' + v}</span>`).join('<br>')
    + `<br>outcome: ${D.success ? 'success' : (D.truncated ? 'timeout' : 'failure')} in ${D.length} steps; attribution counts ${JSON.stringify(M.attribution_counts)}`
    + (M.perfect_dynamics_same_value ? `; same episode with perfect dynamics + same learned value: ${M.perfect_dynamics_same_value.success ? 'success' : 'failure'} in ${M.perfect_dynamics_same_value.length} steps` : '');
  document.querySelectorAll('.badge').forEach(b => b.onclick = () => { if (b.dataset.t !== '') { t = +b.dataset.t; render(); } });
  const tl = $('timeline'), letter = {};
  marks.forEach(([k, , v]) => { if (v !== null) letter[v] = (letter[v] || '') + k; });
  D.steps.forEach((s, i) => {
    const e = document.createElement('div'); e.className = 'tick'; e.style.background = ATTR[M.attribution[i]];
    e.textContent = letter[i] || ''; e.title = `step ${i}: ${M.attribution[i]}, regret ${f(s.metrics.regret)}`;
    e.onclick = () => { t = i; render(); }; tl.appendChild(e);
  });
  $('slider').max = D.steps.length - 1; $('slider').oninput = e => { t = +e.target.value; render(); };
  $('prev').onclick = () => { t = Math.max(0, t-1); render(); }; $('next').onclick = () => { t = Math.min(D.steps.length-1, t+1); render(); };
  document.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') $('prev').click(); if (e.key === 'ArrowRight') $('next').click(); });
  document.querySelectorAll('input[name=track]').forEach(r => r.onchange = e => { track = e.target.value; render(); });
  render();
}
init();
"""

BODY = """
<div class="viz-root">
<h1 id="title"></h1><div class="muted" id="model"></div><div class="muted" id="cats"></div>
<details><summary id="checksum">consistency checks</summary><div id="checks"></div></details>
<h2>Failure analysis</h2><div id="markers"></div>
<div class="legend muted"><span><i class="sw" style="background:var(--grid)"></i>Q*-optimal action</span>
<span><i class="sw" style="background:var(--series-2)"></i>suboptimal; perfect dynamics (same heads) would be optimal</span>
<span><i class="sw" style="background:var(--series-1)"></i>suboptimal; perfect dynamics would also be suboptimal</span></div>
<div class="timeline" id="timeline"></div>
<div><button id="prev">◀</button> <input type="range" id="slider" min="0" value="0" style="width:340px"> <button id="next">▶</button>
<span id="stepno" class="muted"></span> <span class="muted">(← → keys)</span></div>
<div class="row">
<div class="panel"><h2>Agent side: inputs and the model's own computation</h2>
<div class="row"><figure style="margin:0"><canvas id="obs"></canvas><figcaption>observation o_t</figcaption></figure>
<figure style="margin:0"><canvas id="nextobs"></canvas><figcaption id="nextcap"></figcaption></figure></div>
<p>executed action: <b id="action"></b></p><p id="plan"></p>
<h3>First-action values (planner reduction)</h3><div id="fav"></div>
<h3>Model predictions along c* (latent; shown as numbers only)</h3><div id="pred"></div>
<h3>Realized consequence</h3><p id="realized"></p></div>
<div class="panel priv"><h2>Simulator and oracle: debugging only</h2>
<div class="row"><canvas id="map"></canvas><div class="legend muted" style="flex-direction:column;display:flex">
<span><i class="sw" style="background:var(--series-2)"></i>true path of c* (solid)</span>
<span><i class="sw" style="background:var(--series-3)"></i>true path of the oracle-best sequence (dashed)</span>
<span><i class="sw" style="background:var(--series-4)"></i>model's believed path: nearest actual-observation latent to each prediction (dotted; a reading aid only, ambiguous when different poses give near-identical views)</span>
<span><i class="sw" style="background:var(--critical)"></i>agent pose</span></div></div>
<h3>Oracle first-action values</h3><div id="oracle"></div>
<h3>Complete-sequence values</h3><div id="seqvals"></div>
<h3>Rollout: actual observations along a sequence</h3>
<label><input type="radio" name="track" value="selected" checked> model-selected c*</label>
<label><input type="radio" name="track" value="oracle_best"> oracle-best</label>
<label><input type="radio" name="track" value="sim_latent_best"> best under perfect dynamics</label>
<p class="muted">Frames are actual simulator observations at the true future poses. Numbers compare the model's predicted latent ẑ_k with the encoded actual observation z_k.</p>
<div class="film" id="film"></div>
<h3>Candidate scores: predicted vs. actual</h3>
<div class="legend muted"><span><i class="sw" style="background:var(--series-2)"></i>model-selected c*</span>
<span><i class="sw" style="background:var(--series-3)"></i>oracle-best (argmax G_sim)</span>
<span><i class="sw" style="background:var(--series-1)"></i>other candidates</span><span>diagonal: J_model = G_sim</span></div>
<svg id="scatter" width="360" height="260"></svg><div class="muted" id="scatter-note"></div></div>
</div></div>
"""


def episode_viewer_html(trace: dict[str, Any], meta: dict[str, Any], manifest: dict[str, Any]) -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>episode {trace['env_seed']} H={trace['horizon']}</title><style>{STYLE}</style></head><body>"
            f"{BODY}<script type='application/json' id='data'>{_embed(viewer_payload(trace, meta, manifest))}</script>"
            f"<script>{SCRIPT}</script></body></html>")


def index_html(manifest: dict[str, Any]) -> str:
    rows = []
    for seed, meta in sorted(manifest["episodes"].items(), key=lambda kv: int(kv[0])):
        m = meta["markers"]
        pd = m.get("perfect_dynamics_same_value")
        cells = [f"<a href='seed{seed}/viewer.html'>{seed}</a>", ", ".join(meta["categories"]),
                 "success" if m["outcome"]["success"] else "failure", m["outcome"]["length"],
                 *[("—" if m[k] is None else m[k]) for k in ("first_significant_prediction_error",
                   "first_oracle_disagreement", "first_overestimated_selection", "first_dynamics_caused_suboptimal")],
                 m["attribution_counts"]["dynamics"], m["attribution_counts"]["not_dynamics"],
                 "n/a" if pd is None else ("success" if pd["success"] else "failure"),
                 "✓" if meta["all_checks_passed"] else "<b class='bad'>✗</b>"]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    cats = manifest["selection"].get("categories", {})
    selection = "; ".join(f"{k}: {len(v['env_seeds'])} of {v['population']}" for k, v in cats.items()) or html.escape(
        json.dumps(manifest["selection"]["rule"]))
    head = ["env seed", "selected as", "outcome", "length", "first P", "first O", "first E", "first D",
            "suboptimal (dynamics)", "suboptimal (other)", "perfect dynamics, same value", "checks"]
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>inspection H={manifest['horizon']}</title>"
            f"<style>{STYLE}</style></head><body><div class='viz-root'><h1>Inspected episodes, H={manifest['horizon']}</h1>"
            f"<p class='muted'>{html.escape(manifest['model'])}</p>"
            f"<p>Selection rule {html.escape(json.dumps(manifest['selection']['rule']))}: {selection}</p>"
            f"<p class='muted'>P: one-step feature MSE above {manifest['error_threshold']['value']:.3f} "
            f"({manifest['error_threshold']['ratio']} × the test-split one-step MSE of the "
            f"{'model' if manifest['error_threshold']['reference'] == 'model' else 'copy baseline'}). "
            f"O: executed action not Q*-optimal. "
            f"E: J_model(c*) − G_sim(c*) above the action gap. D: suboptimal step that perfect dynamics with the same heads "
            f"would have got right.</p><table><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr>{''.join(rows)}</table>"
            f"</div></body></html>")
