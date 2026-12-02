'use strict';
// Data-driven scenes for the deck. Every number drawn here comes from window.DECK_DATA (data/deck_data.js, built by
// build/build_assets.py from the H4 logs, results.json and the cited reports). Nothing is hand-typed except labels.
// A scene factory is (el, element, frozen) -> { start(element), stop() }; frozen draws the final frame (thumbnails, PDF).
(function () {
  const NS = 'http://www.w3.org/2000/svg', D = window.DECK_DATA;
  const C = { L: '#315F8C', P: '#70263D', ink: '#252B35', grey: '#8A8F98', rule: '#D8D2CB', wall: '#3A404A', floor: '#FFFFFF', ivory: '#F7F4F1' };
  const NAME = { L: 'Learned dynamics', P: 'True rendered futures' };
  const SUB = { L: 'imagined futures from the learned model', P: 'simulator renders each candidate’s real future' };
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), ease = t => t * t * (3 - 2 * t);
  function S(tag, attrs, parent, text) { const n = document.createElementNS(NS, tag); for (const k in attrs || {}) n.setAttribute(k, attrs[k]); if (text !== undefined) n.textContent = text; if (parent) parent.append(n); return n }
  function H(tag, css, parent, html) { const n = document.createElement(tag); if (css) n.style.cssText = css; if (html !== undefined) n.innerHTML = html; if (parent) parent.append(n); return n }
  function root(el) { el.replaceChildren(); const r = H('div', '', el); r.className = 'sc'; const s = S('svg', { width: 1324, height: 745, viewBox: '0 0 1324 745' }, r); s.style.position = 'absolute'; s.style.left = s.style.top = '0'; return { r, s } }
  const fmt = v => (v < 0 ? '−' : '') + Math.abs(v);   // typographic minus
  const rgb = a => `rgb(${a.map(v => Math.round(v * 255)).join(',')})`;
  // A clock that runs while the scene is active; frozen scenes jump to the end.
  function runner(draw, total, frozen) {
    let raf = 0, t0 = 0;
    const loop = now => { const t = now - t0; draw(t); if (t < total) raf = requestAnimationFrame(loop) };
    if (frozen) draw(1e9);
    return { start() { cancelAnimationFrame(raf); t0 = performance.now(); draw(0); raf = requestAnimationFrame(loop) }, stop() { cancelAnimationFrame(raf) } };
  }

  // ---------- privileged top-down maze (layout/targets from the verified replay; positions from the episode log) ----------
  function maze(parent, ep, x, y, size) {
    const n = ep.layout.length, c = size / n, g = S('g', { transform: `translate(${x},${y})` }, parent);
    S('rect', { x: 0, y: 0, width: size, height: size, fill: C.floor }, g);
    ep.layout.forEach((row, yy) => row.forEach((free, xx) => { if (!free) S('rect', { x: xx * c, y: (n - 1 - yy) * c, width: c + .3, height: c + .3, fill: C.wall }, g) }));
    S('rect', { x: 0, y: 0, width: size, height: size, fill: 'none', stroke: C.wall, 'stroke-width': 2 }, g);
    const px = (gx, gy) => [gx * c, (n - gy) * c];   // grid y points up (layout row 0 = bottom); SVG y points down
    const targets = ep.target_pos.map((p, i) => { const [a, b] = px(p[0], p[1]); return S('rect', { x: a - c * .22, y: b - c * .22, width: c * .44, height: c * .44, rx: 2, fill: rgb(ep.target_rgb[i]), stroke: '#fff', 'stroke-width': 1.5 }, g) });
    const ring = S('rect', { width: c * .7, height: c * .7, rx: 4, fill: 'none', stroke: C.ink, 'stroke-width': 1.6, 'stroke-dasharray': '3 2' }, g);
    return { g, c, px, targets, ring, n };
  }
  function trail(m, color, w = 2.2) { return S('polyline', { fill: 'none', stroke: color, 'stroke-width': w, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', 'stroke-opacity': .85 }, m.g) }
  function agent(m, color) { const g = S('g', {}, m.g); S('line', { x1: 0, y1: 0, x2: m.c * .42, y2: 0, stroke: color, 'stroke-width': 2.4, 'stroke-linecap': 'round' }, g); S('circle', { r: m.c * .2, fill: color, stroke: '#fff', 'stroke-width': 1.5 }, g); return g }
  function pose(m, ep, k, tr, ag) {
    k = Math.max(0, Math.min(ep.xy.length - 1, k));
    if (tr) { let s = ''; for (let i = 0; i <= k; i++) { const [a, b] = m.px(ep.xy[i][0], ep.xy[i][1]); s += a.toFixed(1) + ',' + b.toFixed(1) + ' ' } tr.setAttribute('points', s) }
    if (ag) { const [a, b] = m.px(ep.xy[k][0], ep.xy[k][1]); ag.setAttribute('transform', `translate(${a},${b}) rotate(${-ep.heading[k]})`) }
    const ti = ep.target_ix[k], [tx, ty] = m.px(ep.target_pos[ti][0], ep.target_pos[ti][1]);
    m.ring.setAttribute('x', tx - m.c * .35); m.ring.setAttribute('y', ty - m.c * .35);
    return ep.events.filter(e => e <= k).length;
  }
  function video(parent, src, poster, css) { const v = H('video', css, parent); v.src = src; v.poster = poster; v.muted = true; v.playsInline = true; v.preload = 'auto'; return v }
  function img(parent, src, css) { const i = H('img', css, parent); i.src = src; i.style.imageRendering = 'pixelated'; return i }
  const heroKey = () => D.selection.pairs.representative_median.key;

  const SCENES = {};

  // ---------- 1. synchronized H4 pair: agent's camera + privileged top-down, both conditions on one clock ----------
  SCENES.hero = (el, e, frozen) => {
    const { r, s } = root(el), key = heroKey(), pk = D.selection.pairs.representative_median, F = D.fps, N = 1000, PRE = 900;
    const col = {}, last = {};
    for (const c of 'LP') {
      const x0 = c === 'L' ? 40 : 684, ep = D.episodes[key + '_' + c], V = 290;
      H('div', `position:absolute;left:${x0}px;top:120px;font:600 21px var(--sans);color:${C[c]}`, r, `<span class="chip" style="background:${C[c]}"></span>${NAME[c]}`);
      H('div', `position:absolute;left:${x0 + 20}px;top:148px;font:15px var(--sans);color:#252B35`, r, SUB[c]);
      const vcss = `position:absolute;left:${x0}px;top:182px;width:${V}px;height:${V}px;border-radius:2px`;
      const v = frozen ? img(r, `assets/video/ego_${key}_${c}_last.jpg`, vcss) : video(r, `assets/video/ego_${key}_${c}.mp4`, `assets/video/ego_${key}_${c}.jpg`, vcss);
      S('text', { x: x0, y: 494, class: 'lab' }, s, 'Agent’s input · 64×64 camera');
      const m = maze(s, ep, x0 + V + 16, 182, V);
      S('text', { x: x0 + V + 16, y: 494, class: 'priv' }, s, 'Privileged top-down · not seen by the agent');
      const tr = trail(m, C[c]), ag = agent(m, C[c]);
      const cnt = H('div', `position:absolute;left:${x0}px;top:512px;font:15px var(--sans);color:#252B35`, r, '');
      const num = H('span', `font:600 44px var(--serif);color:${C[c]};margin-right:10px;display:inline-block;transform-origin:30% 60%`, cnt, '0');
      const unit = H('span', '', cnt, 'targets collected');
      const stats = H('div', `position:absolute;left:${x0}px;top:586px;width:596px;font:16px var(--sans);color:${C.ink};opacity:0;transition:opacity .6s`, r,
        `<b>${ep.cells}</b> distinct cells &nbsp;·&nbsp; path <b>${ep.path.toFixed(0)}</b> grid units`);
      col[c] = { ep, v, m, tr, ag, num, unit, stats }; last[c] = -1;
    }
    const clock = S('text', { x: 1280, y: 104, 'text-anchor': 'end', style: 'font:500 15px var(--sans);fill:#252B35;font-variant-numeric:tabular-nums' }, s, '');
    const div = H('div', `position:absolute;left:880px;top:110px;width:400px;text-align:right;font:italic 14px var(--sans);color:#252B35;opacity:0;transition:opacity .5s`, r, `trajectories diverge at step ${pk.diverge}`);
    H('div', `position:absolute;left:40px;top:664px;width:1240px;font:14px/1.5 var(--sans);color:#252B35;border-top:1px solid ${C.rule};padding:10px 240px 0 0`, r,
      `One illustrative pair (maze ${pk.maze}, seed ${pk.seed}). Chosen by a rule fixed before replay: its difference equals the 40-pair median, −1 target. An illustration, not aggregate evidence. Simulator replay verified against the log at every step.`);
    let raf = 0, t0 = 0;
    function draw(k) {
      clock.textContent = `step ${Math.min(k, N)} / ${N}`;
      for (const c of 'LP') {
        const o = col[c], n = pose(o.m, o.ep, k, o.tr, o.ag);
        if (n !== last[c]) { o.num.textContent = n; o.unit.textContent = n === 1 ? 'target collected' : 'targets collected'; if (last[c] >= 0 && n > last[c] && !frozen) o.num.animate([{ transform: 'scale(1.5)' }, { transform: 'scale(1)' }], { duration: 650, easing: 'cubic-bezier(.2,.8,.2,1)' }); last[c] = n }
        o.stats.style.opacity = k >= N ? 1 : 0;
      }
      div.style.opacity = k >= pk.diverge && k < N ? 1 : 0;
    }
    if (frozen) { draw(N); return { start() { }, stop() { } } }
    const tick = now => {
      const t = Math.max(0, now - t0 - PRE) / 1000, k = Math.min(N, Math.floor(t * F));
      for (const c of 'LP') { const v = col[c].v; if (t > 0 && v.paused && k < N) { const p = v.play(); if (p) p.catch(() => { }) } if (t > 0 && Math.abs(v.currentTime - Math.min(t, v.duration || 99)) > .12) v.currentTime = Math.min(t, (v.duration || 99) - .01) }
      draw(k); if (k < N) raf = requestAnimationFrame(tick);
    };
    return {
      start() { cancelAnimationFrame(raf); for (const c of 'LP') { last[c] = -1; const v = col[c].v; v.pause(); try { v.currentTime = 0 } catch (x) { } } t0 = performance.now(); draw(0); raf = requestAnimationFrame(tick) },
      stop() { cancelAnimationFrame(raf); for (const c of 'LP') col[c].v.pause() }
    };
  };

  // ---------- 2. Memory Maze: what the agent sees vs the privileged map ----------
  SCENES.ego = (el, e, frozen) => {
    const { r, s } = root(el), key = heroKey(), ep = D.episodes[key + '_L'], F = D.fps;
    const vcss = 'position:absolute;left:96px;top:150px;width:420px;height:420px';
    const v = frozen ? img(r, `assets/video/ego_${key}_L_f${ep.events[0] + 2}.jpg`, vcss) : video(r, `assets/video/ego_${key}_L.mp4`, `assets/video/ego_${key}_L.jpg`, vcss);
    if (!frozen) v.loop = true;
    S('text', { x: 96, y: 596, class: 'lab' }, s, 'Agent’s input: 64×64 first-person image');
    S('text', { x: 96, y: 620, style: 'font:16px var(--sans);fill:#252B35' }, s, 'Border colour: which target to find next, not where it is.');
    S('text', { x: 96, y: 644, style: 'font:16px var(--sans);fill:#252B35' }, s, '1,000 steps per episode, +1 for each target reached.');
    const m = maze(s, ep, 612, 150, 420);
    S('text', { x: 612, y: 596, class: 'lab' }, s, 'Privileged top-down (visualisation only)');
    S('text', { x: 612, y: 620, style: 'font:16px var(--sans);fill:#252B35' }, s, 'Dashed ring: current target. The agent never sees this view.');
    const tr = trail(m, C.L, 2), ag = agent(m, C.L);
    const note = H('div', `position:absolute;left:612px;top:632px;width:420px;font:italic 600 15px var(--serif);color:${C.ink};opacity:0;transition:opacity .4s`, r, 'Target reached: the border switches colour');
    const draw = k => { pose(m, ep, k, tr, ag); const recent = ep.events.some(ev => k >= ev && k < ev + 3 * F); note.style.opacity = recent ? 1 : 0 };
    if (frozen) { draw(ep.events[0] + 2); return { start() { }, stop() { } } }
    let raf = 0;
    const tick = () => { draw(Math.min(1000, Math.floor(v.currentTime * F))); raf = requestAnimationFrame(tick) };
    return { start() { cancelAnimationFrame(raf); try { v.currentTime = 0 } catch (x) { } const p = v.play(); if (p) p.catch(() => { }); raf = requestAnimationFrame(tick) }, stop() { cancelAnimationFrame(raf); v.pause() } };
  };

  // ---------- 3. three pairs at the 25th / 50th / 75th percentile of the paired difference ----------
  SCENES.multiples = (el, e, frozen) => {
    const { r, s } = root(el), P = D.selection.pairs, order = [['q25', '25th percentile'], ['representative_median', 'median'], ['q75', '75th percentile']];
    const items = [];
    order.forEach(([name, label], i) => {
      const pk = P[name], x0 = 52 + i * 414, eL = D.episodes[pk.key + '_L'], eP = D.episodes[pk.key + '_P'];
      S('text', { x: x0, y: 150, style: 'font:600 17px var(--sans);fill:' + C.ink }, s, `${label} · difference ${eP.targets - eL.targets > 0 ? '+' : eP.targets - eL.targets < 0 ? '−' : ''}${Math.abs(eP.targets - eL.targets)}`);
      S('text', { x: x0, y: 172, style: 'font:14px var(--sans);fill:#252B35' }, s, `maze ${pk.maze}, seed ${pk.seed}`);
      for (const [j, c, ep] of [[0, 'L', eL], [1, 'P', eP]]) {
        const mx = x0 + j * 190, m = maze(s, ep, mx, 190, 176), tr = trail(m, C[c], 1.6);
        S('text', { x: mx, y: 392, style: `font:600 14px var(--sans);fill:${C[c]}` }, s, NAME[c].split(' ')[0] + (c === 'P' ? ' futures' : ''));
        S('text', { x: mx, y: 414, style: 'font:14px var(--sans);fill:' + C.ink }, s, `${ep.targets} target${ep.targets === 1 ? '' : 's'} · ${ep.cells} cells`);
        items.push({ m, tr, ep });
      }
    });
    H('div', `position:absolute;left:52px;top:446px;width:1220px;font:15px var(--sans);color:#252B35;line-height:1.5`, r,
      'Pairs chosen by a fixed rule from the 40-pair distribution (not by appearance). Full 1,000-step paths, privileged top-down view. Illustrations only; the aggregate result follows.');
    return runner(t => { const q = ease(clamp((t - 500) / 2200)); for (const it of items) pose(it.m, it.ep, Math.floor(q * 1000), it.tr, null) }, 2800, frozen);
  };

  // ---------- 4. primary result: connected pairs + distribution of paired differences with both intervals ----------
  SCENES.pairs = (el, e, frozen) => {
    const { r, s } = root(el), T = D.h4.targets, pairs = D.h4.pairs, n = pairs.length;
    // left: connected-pair plot
    const vmax = Math.max(...pairs.map(p => Math.max(p.targetsL, p.targetsP))), yv = v => 600 - v * (390 / vmax), xL = 220, xP = 470;
    for (let v = 0; v <= vmax; v++) { S('line', { x1: 100, x2: 520, y1: yv(v), y2: yv(v), stroke: C.rule, 'stroke-width': v ? .7 : 1.2 }, s); S('text', { x: 86, y: yv(v) + 5, 'text-anchor': 'end', style: 'font:13px var(--sans);fill:#252B35' }, s, v) }
    S('text', { x: 52, y: 186, style: 'font:13px var(--sans);fill:#252B35' }, s, 'targets per episode');
    S('text', { x: xL, y: 630, 'text-anchor': 'middle', style: `font:600 15px var(--sans);fill:${C.L}` }, s, 'Learned');
    S('text', { x: xP, y: 630, 'text-anchor': 'middle', style: `font:600 15px var(--sans);fill:${C.P}` }, s, 'True futures');
    const jit = i => ((i * 37) % 11 - 5) * .03;   // deterministic vertical jitter (±0.15 target) so overlapping pairs stay visible
    const lines = pairs.map((p, i) => {
      const d = p.targetsP - p.targetsL, col = d < 0 ? C.L : d > 0 ? C.P : C.grey;
      const g = S('g', { opacity: 0 }, s);
      S('line', { x1: xL, y1: yv(p.targetsL + jit(i)), x2: xP, y2: yv(p.targetsP + jit(i + 3)), stroke: col, 'stroke-width': 1.3, 'stroke-opacity': .55 }, g);
      S('circle', { cx: xL, cy: yv(p.targetsL + jit(i)), r: 3, fill: C.L }, g); S('circle', { cx: xP, cy: yv(p.targetsP + jit(i + 3)), r: 3, fill: C.P }, g);
      return g;
    });
    const means = S('g', { opacity: 0 }, s);
    S('line', { x1: xL, y1: yv(T.mean_L), x2: xP, y2: yv(T.mean_P), stroke: C.ink, 'stroke-width': 3 }, means);
    for (const [x, v, c, a] of [[xL, T.mean_L, C.L, 'end'], [xP, T.mean_P, C.P, 'start']]) { S('circle', { cx: x, cy: yv(v), r: 8, fill: c, stroke: '#fff', 'stroke-width': 2 }, means); S('text', { x: x + (a === 'end' ? -16 : 16), y: yv(v) - 12, 'text-anchor': a, style: `font:600 18px var(--serif);fill:${c}` }, means, 'mean ' + v.toFixed(3)) }
    const counts = H('div', 'position:absolute;left:96px;top:650px;width:420px;font:14px var(--sans);color:#252B35;opacity:0;transition:opacity .5s', r,
      `<span style="color:${C.L}">■</span> ${pairs.filter(p => p.targetsP < p.targetsL).length} favour learned &nbsp; <span style="color:${C.grey}">■</span> ${pairs.filter(p => p.targetsP === p.targetsL).length} tie &nbsp; <span style="color:${C.P}">■</span> ${pairs.filter(p => p.targetsP > p.targetsL).length} favour true futures`);
    // right: unit dot plot of paired differences, mean and intervals
    const x = d => 900 + d * 40, base = 468, dots = [], cnt = {};
    S('line', { x1: x(-6.5), x2: x(7.5), y1: base + 12, y2: base + 12, stroke: C.ink, 'stroke-width': 1 }, s);
    for (let d = -6; d <= 7; d++) S('text', { x: x(d), y: base + 32, 'text-anchor': 'middle', style: 'font:13px var(--sans);fill:#252B35' }, s, d > 0 ? '+' + d : d < 0 ? '−' + (-d) : '0');
    S('text', { x: x(.5), y: base + 54, 'text-anchor': 'middle', style: 'font:13px var(--sans);fill:#252B35' }, s, 'paired difference: true futures − learned (targets)');
    S('line', { x1: x(0), x2: x(0), y1: 196, y2: 610, stroke: C.grey, 'stroke-dasharray': '4 4' }, s);
    pairs.forEach(p => { const d = p.targetsP - p.targetsL, k = cnt[d] = (cnt[d] || 0) + 1; dots.push(S('circle', { cx: x(d), cy: base - (k - 1) * 14, r: 6, fill: d < 0 ? C.L : d > 0 ? C.P : C.grey, 'fill-opacity': .85, opacity: 0 }, s)) });
    const ci = S('g', { opacity: 0 }, s), yc = 580, ys = 618;
    const bar = (lo, hi, y, w, lab) => { S('line', { x1: x(lo), x2: x(hi), y1: y, y2: y, stroke: C.ink, 'stroke-width': w, 'stroke-linecap': 'butt' }, ci); for (const v of [lo, hi]) S('line', { x1: x(v), x2: x(v), y1: y - 6, y2: y + 6, stroke: C.ink, 'stroke-width': 1.5 }, ci); S('text', { x: x(1.3), y: y + 5, style: 'font:13.5px var(--sans);fill:' + C.ink }, ci, lab) };
    bar(T.ci95_maze_cluster[0], T.ci95_maze_cluster[1], yc, 4, `maze-cluster bootstrap 95% CI [${fmt(T.ci95_maze_cluster[0].toFixed(3))}, ${fmt(T.ci95_maze_cluster[1].toFixed(3))}]`);
    bar(T.seed_t_ci[0], T.seed_t_ci[1], ys, 2, `seed-level t interval [${fmt(T.seed_t_ci[0].toFixed(3))}, ${fmt(T.seed_t_ci[1].toFixed(3))}]`);
    S('circle', { cx: x(T.mean_D), cy: yc, r: 7, fill: C.ink }, ci);
    const scope = H('div', `position:absolute;left:660px;top:640px;width:610px;font:14px/1.5 var(--sans);color:${C.ink};opacity:0;transition:opacity .6s`, r,
      '<b>Removing prediction error lowered the score.</b> Scope: one frozen H = 4 random-shooting planner that failed our own value and candidate checks; 40 pairs, 20 development mazes, 5 training seeds; not yet confirmed on fresh mazes.');
    S('text', { x: x(T.mean_D), y: yc - 14, 'text-anchor': 'middle', style: 'font:600 20px var(--serif);fill:' + C.ink }, ci, '−' + Math.abs(T.mean_D).toFixed(3));
    return runner(t => {
      lines.forEach((g, i) => g.setAttribute('opacity', clamp((t - 300 - i * 35) / 300)));
      const tm = 300 + n * 35 + 200; means.setAttribute('opacity', clamp((t - tm) / 400)); counts.style.opacity = t > tm ? 1 : 0;
      dots.forEach((c, i) => c.setAttribute('opacity', clamp((t - tm - 300 - i * 25) / 250)));
      ci.setAttribute('opacity', clamp((t - tm - 400 - n * 25) / 500)); scope.style.opacity = t > tm + 600 + n * 25 ? 1 : 0;
    }, 300 + n * 35 + 200 + 400 + n * 25 + 600, frozen);
  };

  // ---------- 5. coverage: hero pair accumulating + all 40 pairs ----------
  SCENES.coverage = (el, e, frozen) => {
    const { r, s } = root(el), key = heroKey(), cv = D.h4.coverage, ci = D.h4.coverage_ci.cells, pairs = D.h4.pairs, grids = [];
    for (const [j, c] of [[0, 'L'], [1, 'P']]) {
      const ep = D.episodes[key + '_' + c], x0 = 52 + j * 300, m = maze(s, ep, x0, 176, 270);
      m.ring.setAttribute('visibility', 'hidden'); m.targets.forEach(t => t.setAttribute('opacity', .35));
      const cells = new Map(); const fill = S('g', {}, m.g); m.g.insertBefore(fill, m.targets[0]);
      S('text', { x: x0, y: 164, style: `font:600 16px var(--sans);fill:${C[c]}` }, s, NAME[c]);
      const lab = S('text', { x: x0, y: 474, style: 'font:15px var(--sans);fill:' + C.ink }, s, '');
      grids.push({ ep, m, cells, fill, lab, c });
    }
    S('text', { x: 52, y: 500, class: 'priv' }, s, `Illustrative pair (maze ${key.replace('_s', ', seed ')}); privileged top-down; shade = visits per cell`);
    // right: distinct cells per episode, all 40 pairs
    const xv = v => 760 + v * 7.4, rowL = 300, rowP = 400;
    for (let v = 0; v <= 70; v += 10) { S('line', { x1: xv(v), x2: xv(v), y1: 250, y2: 440, stroke: C.rule, 'stroke-width': .7 }, s); S('text', { x: xv(v), y: 462, 'text-anchor': 'middle', style: 'font:13px var(--sans);fill:#252B35' }, s, v) }
    S('text', { x: xv(35), y: 486, 'text-anchor': 'middle', style: 'font:13px var(--sans);fill:#252B35' }, s, 'distinct grid cells visited per 1,000-step episode');
    S('text', { x: 740, y: rowL + 5, 'text-anchor': 'end', style: `font:600 14px var(--sans);fill:${C.L}` }, s, 'Learned');
    S('text', { x: 740, y: rowP + 5, 'text-anchor': 'end', style: `font:600 14px var(--sans);fill:${C.P}` }, s, 'True futures');
    const dots = [], seen = {};
    pairs.forEach(p => { for (const [c, v, y] of [['L', p.cellsL, rowL], ['P', p.cellsP, rowP]]) { const k = c + v, o = seen[k] = (seen[k] || 0) + 1; dots.push(S('circle', { cx: xv(v), cy: y - 18 + ((o - 1) % 5) * 9, r: 3.6, fill: C[c], 'fill-opacity': .75, opacity: 0 }, s)) } });
    const mg = S('g', { opacity: 0 }, s);
    for (const [v, y, c] of [[cv.cellsL, rowL, 'L'], [cv.cellsP, rowP, 'P']]) { S('line', { x1: xv(v), x2: xv(v), y1: y - 30, y2: y + 30, stroke: C.ink, 'stroke-width': 2.5 }, mg); S('text', { x: xv(v), y: y - 36, 'text-anchor': 'middle', style: `font:600 17px var(--serif);fill:${C[c]}` }, mg, 'mean ' + v.toFixed(1)) }
    const txt = H('div', `position:absolute;left:760px;top:520px;width:520px;font:16px/1.55 var(--sans);color:${C.ink};opacity:0;transition:opacity .5s`, r,
      `Difference ${fmt(ci[0])} cells, 95% CI [${fmt(ci[1])}, ${fmt(ci[2])}] (maze-clustered). Path length ${cv.pathL.toFixed(1)} vs ${cv.pathP.toFixed(1)} grid units; same mix of actions.<br><b>Exploratory:</b> describes behaviour, not a mechanism.`);
    function drawGrid(gr, k) {
      const counts = {}; for (let i = 0; i <= k; i++) { const id = Math.floor(gr.ep.xy[i][0]) + ',' + Math.floor(gr.ep.xy[i][1]); counts[id] = (counts[id] || 0) + 1 }
      for (const id in counts) { let rc = gr.cells.get(id); if (!rc) { const [cx, cy] = id.split(',').map(Number), [a, b] = gr.m.px(cx, cy + 1); rc = S('rect', { x: a + 1, y: b + 1, width: gr.m.c - 2, height: gr.m.c - 2, fill: C[gr.c] }, gr.fill); gr.cells.set(id, rc) } rc.setAttribute('fill-opacity', (.18 + .7 * Math.min(1, Math.log1p(counts[id]) / Math.log1p(120))).toFixed(2)) }
      for (const [id, rc] of gr.cells) if (!(id in counts)) { rc.remove(); gr.cells.delete(id) }
      gr.lab.textContent = `${Object.keys(counts).length} cells visited`;
    }
    return runner(t => {
      const k = Math.floor(ease(clamp((t - 400) / 5200)) * 1000); for (const gr of grids) drawGrid(gr, k);
      dots.forEach((d, i) => d.setAttribute('opacity', clamp((t - 1200 - i * 30) / 300)));
      mg.setAttribute('opacity', clamp((t - 1200 - dots.length * 30) / 500)); txt.style.opacity = t > 1400 + dots.length * 30 ? 1 : 0;
    }, 6000 + dots.length * 30, frozen);
  };

  // ---------- 6. pipeline: one planner, two successor sources ----------
  SCENES.pipeline = (el, e, frozen) => {
    const { r, s } = root(el), parts = [];
    const box = (x, y, w, h, title, sub, col) => { const g = S('g', { opacity: 0 }, s); S('rect', { x, y, width: w, height: h, rx: 6, fill: '#fff', stroke: col || C.ink, 'stroke-width': col ? 2 : 1.2 }, g); S('text', { x: x + w / 2, y: y + (sub ? h / 2 - 3 : h / 2 + 6), 'text-anchor': 'middle', style: `font:700 15.5px var(--serif);fill:${col || C.ink}` }, g, title); if (sub) S('text', { x: x + w / 2, y: y + h / 2 + 18, 'text-anchor': 'middle', style: 'font:500 13px var(--serif);fill:#252B35' }, g, sub); parts.push(g); return g };
    const arrow = (x1, y1, x2, y2) => { const g = S('g', { opacity: 0 }, s); S('line', { x1, y1, x2: x2 - 7, y2, stroke: C.ink, 'stroke-width': 1.4 }, g); S('path', { d: `M${x2},${y2} l-9,-5 v10 z`, fill: C.ink }, g); parts.push(g) };
    const key = heroKey();
    const im = img(r, `assets/video/ego_${key}_L.jpg`, 'position:absolute;left:44px;top:236px;width:118px;height:118px;opacity:0'); parts.push(im);
    const lab = S('text', { x: 44, y: 378, style: 'font:600 13px var(--serif);fill:#252B35', opacity: 0 }, s, 'Camera image oₜ'); parts.push(lab);
    arrow(166, 295, 204, 295); box(206, 262, 130, 66, 'Encoder', 'latent zₜ');
    arrow(338, 295, 376, 295); box(378, 262, 172, 66, '48 candidate plans', '8 per first action · H = 4');
    arrow(552, 295, 600, 210); arrow(552, 295, 600, 380);
    box(602, 172, 270, 76, 'Learned dynamics', 'predict ẑ₁…ẑ₄ from zₜ', C.L);
    box(602, 342, 270, 76, 'True rendered futures', 'restore simulator · render · encode', C.P);
    arrow(874, 210, 922, 290); arrow(874, 380, 922, 300);
    box(924, 258, 186, 76, 'Score each plan', 'J = Σₖ γᵏ pₖ(hit) + γ⁴ V(z₄)');
    arrow(1112, 295, 1150, 295); box(1152, 262, 128, 66, 'Execute best', 'first action');
    const loop = S('g', { opacity: 0 }, s); S('path', { d: 'M1216,330 C1216,480 150,480 104,394', fill: 'none', stroke: C.grey, 'stroke-width': 1.3, 'stroke-dasharray': '5 4' }, loop); S('text', { x: 660, y: 482, 'text-anchor': 'middle', style: 'font:600 15px var(--serif);fill:#252B35' }, loop, 'Repeat for 1,000 steps · closed loop'); parts.push(loop);
    const same = H('div', `position:absolute;left:602px;top:262px;width:270px;text-align:center;font:italic 500 14px var(--serif);color:#252B35;opacity:0`, r, 'only this component differs'); parts.push(same);
    const row = (top, head, body) => H('div', `position:absolute;left:44px;top:${top}px;width:1236px;display:flex;gap:18px;opacity:0`, r,
      `<div style="flex:0 0 112px;font:700 15px/1.55 var(--serif);color:${C.ink}">${head}</div><div style="font:16px/1.55 var(--sans);color:${C.ink}">${body}</div>`);
    parts.push(row(536, 'Held fixed', 'Maze, start state, the 48 candidate plans at every step, and the frozen encoder, hit head and value head (5 training seeds).'));
    parts.push(row(596, 'Caveat', 'By our own pre-registered checks the planner is weak: its value head ranks first actions only weakly (κ = 0.14; 0.5 required), and even the best of 128 random H = 4 plans keeps 65% of a random choice’s regret (35% allowed).'));
    return runner(t => parts.forEach((p, i) => { const o = clamp((t - 200 - i * 170) / 350); if (p.style && p.tagName !== 'g') p.style.opacity = o; else p.setAttribute('opacity', o) }), 200 + parts.length * 170 + 400, frozen);
  };

  // ---------- 7. MiniGrid: success at H = 8 (5 seeds, mean and 95% t-CI over seeds) ----------
  // what differs between rows A-D is only the value head's training data (docs/synthesis_table.md 'change' column)
  const MG_LABEL = { A: 'Value trained on true latents (A)', B: 'Value trained on predicted latents (B)', C: 'Value trained on a 50/50 mix (C)', D: 'Value trained on 1–8-step predictions (D)' };
  SCENES.minigrid = (el, e, frozen) => {
    const { r, s } = root(el), rows = D.minigrid, xv = v => 400 + v * 760, y0 = 200, dy = 62, items = [];
    for (let v = 0; v <= 1.001; v += .2) { S('line', { x1: xv(v), x2: xv(v), y1: 176, y2: 520, stroke: C.rule, 'stroke-width': .7 }, s); S('text', { x: xv(v), y: 542, 'text-anchor': 'middle', style: 'font:13px var(--sans);fill:#252B35' }, s, v.toFixed(1)) }
    S('text', { x: xv(.5), y: 566, 'text-anchor': 'middle', style: 'font:13px var(--sans);fill:#252B35' }, s, 'closed-loop success rate, planning horizon H = 8');
    rows.forEach((d, i) => {
      const y = y0 + i * dy + (d.k === 'R-all' ? 40 : 0), col = d.k === 'R-all' ? C.P : C.L, g = S('g', { opacity: 0 }, s);
      S('text', { x: 380, y: y + 5, 'text-anchor': 'end', style: `font:${d.k === 'R-all' ? 600 : 400} 15px var(--sans);fill:${col}` }, g, d.k === 'R-all' ? 'Perfect dynamics, value A' : MG_LABEL[d.k]);
      S('line', { x1: xv(Math.max(0, d.ci[0])), x2: xv(d.ci[1]), y1: y, y2: y, stroke: col, 'stroke-width': 2 }, g);
      S('circle', { cx: xv(d.v), cy: y, r: 7, fill: col }, g);
      S('text', { x: xv(d.ci[1]) + 12, y: y + 5, style: 'font:600 15px var(--serif);fill:' + C.ink }, g, d.v.toFixed(3)); items.push(g);
    });
    const br = S('g', { opacity: 0 }, s); S('path', { d: `M1170,${y0 - 14} h10 v${3 * dy + 28} h-10`, fill: 'none', stroke: C.grey }, br);
    S('text', { x: 1190, y: y0 + 1.5 * dy - 6, style: 'font:13.5px var(--sans);fill:#252B35' }, br, 'identical dynamics'); S('text', { x: 1190, y: y0 + 1.5 * dy + 12, style: 'font:13.5px var(--sans);fill:#252B35' }, br, 'and prediction error'); items.push(br);
    H('div', `position:absolute;left:52px;top:600px;width:880px;font:14px/1.5 var(--sans);color:#252B35`, r,
      'Exhaustive search over all action sequences; exact optimal reference; 5 seeds × 200 episodes; mean and 95% interval over seeds. H = 8 shown descriptively. Pre-registered contrast, H = 1: C − A = +0.133 [+0.064, +0.202], 5 / 5 seeds.');
    return runner(t => items.forEach((g, i) => g.setAttribute('opacity', clamp((t - 300 - i * 260) / 350))), 300 + items.length * 260 + 400, frozen);
  };

  // ---------- 8. what did not explain it + the H1 null ----------
  SCENES.failures = (el, e, frozen) => {
    const { r, s } = root(el), h1 = D.h1, parts = [];
    const hyp = [
      ['Winner’s curse', 'Exact futures make the max over 48 candidates more optimistic', 'selection bias +0.100 (learned) vs +0.097 (true)'],
      ['Value-input shift', 'True rendered latents fall outside what the value head was trained on', 'true latents in-distribution; learned ones atypically central'],
      ['Hit-head calibration', 'The hit detector is worse on true futures', 'true futures slightly better calibrated (Brier 0.0037 vs 0.0052)'],
    ];
    hyp.forEach(([n, why, got], i) => {
      const y = 182 + i * 120, d = H('div', `position:absolute;left:52px;top:${y}px;width:640px;opacity:0`, r,
        `<div style="font:600 19px var(--sans);color:${C.ink}">${n} <span style="font:600 11px var(--sans);letter-spacing:.08em;color:#fff;background:${C.grey};padding:3px 7px;border-radius:3px;margin-left:8px;vertical-align:3px">TESTED · NOT SUPPORTED</span></div>` +
        `<div style="font:16px/1.45 var(--sans);color:#252B35;margin-top:6px">Hypothesis: ${why}.</div><div style="font:16px/1.45 var(--sans);color:${C.ink}">Found: ${got}.</div>`); parts.push(d);
    });
    const cap1 = H('div', `position:absolute;left:52px;top:540px;width:640px;font:14px/1.5 var(--sans);color:#252B35;opacity:0`, r,
      'Exploratory. Fixed states drawn from the data-collection policy, not the states each agent visited; plans scored against a privileged reference controller. Chosen-plan quality: 0.7031 vs 0.7029.'); parts.push(cap1);
    // H1 unit chart: one square per pair
    const x0 = 790, y0 = 220, sq = 22, gap = 4, g = S('g', { opacity: 0 }, s), cols = 20;
    for (let i = 0; i < h1.n; i++) { const pos = i >= h1.n - h1.pos, cx = x0 + (i % cols) * (sq / 1.6 + gap / 1.6), cy = y0 + Math.floor(i / cols) * (sq / 1.6 + gap / 1.6); S('rect', { x: cx, y: cy, width: sq / 1.6, height: sq / 1.6, rx: 1.5, fill: pos ? C.ink : '#fff', stroke: pos ? C.ink : C.grey, 'stroke-width': .8 }, g) }
    parts.push(g);
    const t1 = H('div', `position:absolute;left:790px;top:150px;width:490px;font:600 19px var(--sans);color:${C.ink};opacity:0`, r, 'Why the H = 1 run was uninformative'); parts.push(t1);
    const t2 = H('div', `position:absolute;left:790px;top:395px;width:490px;font:16px/1.55 var(--sans);color:${C.ink};opacity:0`, r,
      `<b>${h1.zero} / ${h1.n}</b> pairs scored identically (□); ${h1.pos} differed by +1 (■).<br>A no-op leaves the image unchanged, so a memoryless one-step planner that prefers it once keeps preferring it. Both conditions fell into this trap within the first steps (no-op share ${h1.noop_L.toFixed(2)} vs ${h1.noop_P.toFixed(2)}).<br>The null says nothing about whether dynamics errors matter.`); parts.push(t2);
    return runner(t => parts.forEach((p, i) => { const o = clamp((t - 300 - i * 450) / 400); if (p.tagName === 'g') p.setAttribute('opacity', o); else p.style.opacity = o }), 300 + parts.length * 450 + 400, frozen);
  };

  // ---------- 9. the intuition chain ----------
  SCENES.chain = (el, e, frozen) => {
    const { r, s } = root(el), steps = ['Better visual\npredictions', 'Better imagined\nfutures', 'Better action\nrankings', 'Better closed-loop\noutcomes'], parts = [];
    steps.forEach((t, i) => {
      const x = 70 + i * 312, g = S('g', { opacity: 0 }, s);
      S('rect', { x, y: 136, width: 236, height: 96, rx: 8, fill: '#fff', stroke: i === 3 ? C.P : C.ink, 'stroke-width': i === 3 ? 2 : 1.2 }, g);
      t.split('\n').forEach((ln, j) => S('text', { x: x + 118, y: 178 + j * 26, 'text-anchor': 'middle', style: `font:700 18px var(--serif);fill:${C.ink}` }, g, ln)); parts.push(g);
      if (i < 3) { const a = S('g', { opacity: 0 }, s); S('line', { x1: x + 242, x2: x + 300, y1: 184, y2: 184, stroke: C.ink, 'stroke-width': 1.5 }, a); S('path', { d: `M${x + 306},184 l-10,-6 v12 z`, fill: C.ink }, a); S('text', { x: x + 272, y: 168, 'text-anchor': 'middle', style: `font:600 24px var(--serif);fill:${C.P}` }, a, '?'); parts.push(a) }
    });
    const col = (x, head, body) => H('div', `position:absolute;left:${x}px;top:300px;width:540px;opacity:0`, r,
      `<div style="font:700 19px var(--serif);color:${C.ink};margin-bottom:10px">${head}</div><div style="font:17px/1.55 var(--sans);color:${C.ink}">${body}</div>`);
    parts.push(col(70, 'Why it should hold', 'A model-predictive planner acts only by comparing imagined outcomes. If the imagined futures were exact, the only remaining errors would be in how outcomes are scored and which plans are considered.'));
    parts.push(col(694, 'Why it may not', 'A decision depends only on which plan scores highest. Errors that keep the ordering cost nothing; a small error at a decisive transition, such as a wall that blocks a move, can flip the choice.'));
    parts.push(H('div', `position:absolute;left:70px;top:478px;width:1164px;padding-top:16px;border-top:1px solid ${C.rule};font:16px/1.55 var(--sans);color:${C.ink};opacity:0`, r,
      'Known: prediction error and control performance can diverge (Lambert et al., L4DC 2020; Lu et al., arXiv 2611.28919, 2026).<br><b>Our addition:</b> swap one component, hold the rest fixed, and measure fixed-state decisions and closed-loop behaviour.'));
    return runner(t => parts.forEach((p, i) => { const o = clamp((t - 200 - i * 260) / 350); if (p.tagName === 'g') p.setAttribute('opacity', o); else p.style.opacity = o }), 200 + parts.length * 260 + 400, frozen);
  };

  window.SCENES = SCENES;
})();
