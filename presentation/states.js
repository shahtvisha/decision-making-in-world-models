'use strict';
// Presentation states (format of the EyeRobot 2.0 deck: one object per state, persistent elements matched by name).
// v2: content revised after AUDIT.md. Speaker notes target ~5 minutes at ~150 words per minute.
// Type tiers (px on the 1324-wide stage): title 31 Montserrat 700; lead 19; body 16; caption 14; axis 13.
(function () {
  const W = 1324, ink = '#252B35', maroon = '#70263D';
  const display = "'Montserrat',Helvetica,Arial,sans-serif";   // bundled display face; body text uses Helvetica (EyeRobot 2.0)
  const T = (name, content, left, top, width, height, size, o = {}) => ({ name, content, position: { left, top, width, height }, textStyle: { typeface: o.display ? display : "Helvetica,Arial,sans-serif", fontSize: size, color: o.color || ink, alignment: o.align || 'left', bold: o.bold, italic: o.italic, lineHeight: o.lh }, zIndex: 7, entryDraw: o.entry, entryDelay: o.delay, entryDuration: o.dur });
  const section = (label) => T('!!section', label, 52, 30, 900, 20, 13, { display: true, bold: true });
  const rule = { name: '!!rule', geometry: 'rect', fill: maroon, position: { left: 52, top: 54, width: 36, height: 3 }, zIndex: 7 };
  const title = (text) => T('!!title', text, 52, 64, 1220, 50, 31, { display: true, bold: true });
  const scene = (name, sceneName, extra = {}) => ({ name, scene: sceneName, position: { left: 0, top: 0, width: W, height: 745 }, zIndex: 3, ...extra });
  const head = (sec, ttl) => [section(sec), rule, title(ttl)];
  // conclusion column: a short header and two short claims; status tiers use ink, not the condition colours
  const column = (name, x, header, lines, delay) => [
    { name: name + '-rule', geometry: 'rect', fill: ink, position: { left: x, top: 168, width: 372, height: 1.5 }, zIndex: 7, entryDraw: 'fade', entryDelay: delay },
    T(name + '-h', header, x, 182, 372, 26, 17, { display: true, bold: true, entry: 'fade', delay: delay }),
    { ...T(name, lines.join('\n'), x, 220, 372, 220, 17, { lh: 1.45, entry: 'fade', delay: delay + 150 }), wrap: true },
  ];

  window.DECK_STATES = [
    {
      id: 'title', section: 'intro', sectionTitle: 'Question', description: 'Title', holdSeconds: 20,
      notes: 'A world model lets an agent imagine what each action will do before it acts. We usually judge one by how accurately it predicts the next frames. I want to ask whether that is the right yardstick: if the predictions get better, do the decisions made with them get better?',
      elements: [
        T('!!t-q', 'Do better predictions lead\nto better decisions?', 52, 168, 720, 150, 46, { display: true, bold: true, lh: 1.12 }),
        T('!!t-sub', 'Evaluating vision-based world models in sequential planning', 52, 338, 700, 30, 21),
        { name: '!!t-rule', geometry: 'rect', fill: maroon, position: { left: 52, top: 392, width: 64, height: 3 }, zIndex: 7 },
        T('!!t-auth', 'Tvisha Shah', 52, 410, 600, 26, 18, { display: true, bold: true }),
        T('!!t-src', 'The agent’s own 64×64 camera, Memory Maze, H = 4 experiment', 800, 604, 440, 22, 14, { color: '#000000' }),
        { name: '!!t-video', media: 'video', src: 'assets/video/ego_10218_s0_L.mp4', poster: 'assets/video/ego_10218_s0_L.jpg', loop: true, alt: 'Agent camera, Memory Maze, learned-dynamics episode, maze 10218 seed 0', position: { left: 800, top: 150, width: 440, height: 440 }, zIndex: 2 },
      ],
    },
    {
      id: 'intuition', section: 'intro', sectionTitle: 'Question', description: 'Why it should hold, and why it may not', holdSeconds: 32,
      notes: 'The standard assumption is this chain. It is plausible because a model-predictive planner only acts by comparing imagined outcomes: with exact futures, only the scoring and the choice of plans could still be wrong. But a decision depends only on which plan scores highest. Errors that keep the ordering cost nothing; a small error at a decisive transition, like a wall blocking a move, can flip the choice. That divergence is known. What we add is controlled swaps, measured in closed loop.',
      elements: [scene('!!sc-chain', 'chain')],
    },
    {
      id: 'setup', section: 'setup', sectionTitle: 'Setup', description: 'Planner and intervention', holdSeconds: 40,
      notes: 'The planner encodes the camera image, samples 48 four-step plans, predicts where each leads, scores them with a learned hit head and value function, and takes the first action of the best one, a thousand times per episode. The intervention replaces predicted futures with true ones: we restore the simulator, play each candidate forward, render and encode with the same encoder. Everything else stays identical. One caveat: by our own pre-registered checks, this planner is weak, in both its value head and its candidate set.',
      elements: [T('!!title', 'One planner, two sources of imagined futures', 52, 64, 1220, 50, 31, { display: true, bold: true }), scene('!!sc-pipe', 'pipeline')],
    },
    {
      id: 'minigrid', section: 'minigrid', sectionTitle: 'MiniGrid', description: 'MiniGrid: value training and exact dynamics', holdSeconds: 30,
      notes: 'In MiniGrid, search is exhaustive and the optimal action is known. Exact dynamics helped a lot: 0.86 success against 0.13. The top four rows share the same learned dynamics, so identical prediction error; they differ only in what the value head was trained on. Training it on the model’s own predictions raised success, our pre-registered result at horizon one. Prediction error cannot see that difference.',
      elements: [...head('MiniGrid', 'Same dynamics, same prediction error, different decisions'), scene('!!sc-mg', 'minigrid')],
    },
    {
      id: 'memorymaze', section: 'mm', sectionTitle: 'Memory Maze', description: 'Partial observability', holdSeconds: 20,
      notes: 'Memory Maze is a 3D maze seen from the first person. Each episode lasts a thousand steps and pays one point per target reached. The border colour says which target to find, not where it is. The map on the right is for us; the agent never sees it.',
      elements: [...head('Memory Maze', 'The agent sees only a 64×64 first-person image'), scene('!!sc-ego', 'ego')],
    },
    {
      id: 'hero', section: 'mm', sectionTitle: 'Memory Maze', description: 'Synchronized H = 4 pair', holdSeconds: 35,
      notes: 'This is one pair, replayed in the simulator and checked against the log at every step. Same maze, same start, same candidate plans at every step. On the left the planner scores predicted futures; on the right, true rendered ones. They split after two steps. The left agent sweeps the maze; the right one stays in a small region. I picked this pair by rule: its difference equals the median, minus one target.',
      elements: [...head('Memory Maze · H = 4', 'Same maze, same start, same candidate plans'), scene('!!sc-hero', 'hero')],
    },
    {
      id: 'multiples', section: 'mm', sectionTitle: 'Memory Maze', description: 'Quartile pairs', holdSeconds: 15,
      notes: 'Here are the pairs at the 25th percentile, the median and the 75th percentile. The learned-futures paths are wider in all three, including the pair that tied on targets.',
      elements: [...head('Memory Maze · H = 4', 'Pairs at the quartiles of the paired difference'), scene('!!sc-mult', 'multiples')],
    },
    {
      id: 'result', section: 'result', sectionTitle: 'Result', description: 'Primary paired result', holdSeconds: 35,
      notes: 'Across all forty pairs, true futures lowered the score from 2.075 to 1.125 targets per episode, a difference of minus 0.95 with a maze-clustered interval of minus 1.475 to minus 0.325. Twenty-seven pairs favour learned futures, two favour true ones. This was our pre-registered primary outcome. It is surprising because the swap removes prediction error entirely, and the agent gets worse. What it does not show is that accurate prediction is harmful. This is one planner whose value head and candidate set both failed our checks, on development mazes, without fresh confirmation.',
      elements: [...head('Result · pre-registered primary', 'Exact futures lowered the score by 0.95 targets per episode'), scene('!!sc-pairs', 'pairs')],
    },
    {
      id: 'coverage', section: 'result', sectionTitle: 'Result', description: 'Exploration coverage', holdSeconds: 20,
      notes: 'The clearest behavioural difference is coverage. With true futures the agent visits about 20 distinct cells per episode instead of 38, with the same mix of actions. More ground goes with more targets. This is exploratory and describes what changed, not why.',
      elements: [...head('Behaviour · exploratory', 'With true futures, the agent covered half the ground'), scene('!!sc-cov', 'coverage')],
    },
    {
      id: 'failures', section: 'open', sectionTitle: 'Open questions', description: 'Failed hypotheses and the H = 1 null', holdSeconds: 35,
      notes: 'We tested three explanations at fixed states, scoring plans with a privileged reference controller. True futures did not make the best-of-48 choice more optimistic, did not push the value head off-distribution, and did not hurt the hit head. The chosen plans were equally good, so the mechanism is open. The horizon-one run was null for a different reason: a no-op leaves the image unchanged, so a memoryless one-step planner that prefers it once prefers it forever. Both conditions fell into that trap.',
      elements: [...head('Open question', 'Three explanations tested, none supported'), scene('!!sc-fail', 'failures')],
    },
    {
      id: 'conclusion', section: 'open', sectionTitle: 'Open questions', description: 'Conclusion', holdSeconds: 25,
      notes: 'So, in the settings we tested, better predictions did not reliably give better decisions: exact futures helped in MiniGrid and hurt in Memory Maze, under planners that differ in more than one way. Decision-level measurements caught what prediction error missed. We have not identified the mechanism or confirmed the effect on fresh mazes. The next question is when a better world model helps a planner, and how competent the planner has to be first. Thank you.',
      elements: [...head('Conclusion', 'Better predictions did not reliably give better decisions'),
        ...column('!!c1', 52, 'Supported, in these settings', ['Exact futures lowered H = 4 return for this planner: −0.95 targets, 95% CI [−1.475, −0.325]. Pre-registered.', 'MiniGrid: value training on predicted latents raised success at identical prediction error (C − A +0.133, H = 1).'], 300),
        ...column('!!c2', 476, 'Descriptive', ['With true futures the agent covered half as much ground.', 'Learned predictions were pulled toward typical latent states.'], 800),
        ...column('!!c3', 900, 'Open', ['Why exact futures hurt this planner.', 'Fresh mazes, a competent planner, other horizons.'], 1300),
        { name: '!!c-rule', geometry: 'rect', fill: maroon, position: { left: 52, top: 470, width: 64, height: 3 }, zIndex: 7, entryDraw: 'fade', entryDelay: 1900 },
        T('!!c-next', 'Next: when does a better world model help a planner,\nand how competent must the planner be first?', 52, 490, 1220, 90, 27, { display: true, bold: true, lh: 1.3, entry: 'fade', delay: 1900 }),
      ],
    },
  ];
})();
