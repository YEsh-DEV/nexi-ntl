import React from 'react';
import { animate, cancelFrame, frame } from 'motion';
import { Membrane } from './Membrane';
import { AnimatedIcon } from './icons';
import { TextReveal, VariableProximity } from './text';
import {
  BubbleMe,
  Button,
  InputControl,
  cn,
  useMotionVisibility,
} from './controls';
import { BondField } from './ShaderScene';
import { queryKnowledge } from '../../lib/api';
import './prompt-bond.css';

/* ── Story Beats ────────────────────────────────────────────────────── */

export const beats = [
  { cue: 'Ask SRM University-AP policy or tap a campus query.', label: 'Ready' },
  { cue: 'Bonded. NEXi links your question directly to ordinances.', label: 'Bond' },
  { cue: 'Sent. Searching verified SRM-AP circulars.', label: 'Launch' },
  { cue: 'The exact regulations surface from campus memory.', label: 'Recall' },
  { cue: 'Dual-RAG hybrid retrieval and guardrails woven in.', label: 'Prepare' },
  { cue: 'Verified across campus offices and subagents.', label: 'Reach' },
  { cue: 'A grounded response forms. Citations verified.', label: 'Check' },
  { cue: 'Cited policy brief saved for follow-up questions.', label: 'Keep' },
  { cue: 'A recurring campus question. Pin as an alert?', label: 'Notice' },
  { cue: 'One answer ends. The next starts wiser.', label: 'Again' },
];
const LAST = beats.length - 1;
const IDLE_MS = 9000;

const mem = (title, sub) => ({ kind: 'memory', title, sub, icon: 'brain' });
const mate = (title, initials, sub) => ({ kind: 'teammate', title, sub, initials });
const bot = (title, sub) => ({ kind: 'subagent', title, sub, icon: 'bot' });
const rep = (title, sub) => ({ kind: 'report', title, sub, icon: 'file-text' });
const file = (title, sub) => ({ kind: 'file', title, sub, icon: 'file' });
const skill = (title, sub) => ({ kind: 'skill', title, sub, icon: 'sparkles' });

/** Floating SRM University-AP knowledge & agent environment around the panel. */
const T = {
  ordinances: mem('academic ordinances', 'Section 4.2 & rules'),
  condonationLog: mem('condonation rules', '65–74% medical clause'),
  hostelCode: mem('hostel residence code', 'Clause 8.1 curfew'),
  examPolicy: mem('exam hall policy', 'ID & 10-min entry'),
  seedPolicy: mem('seed grant circular', 'UG/PG research fund'),
  calendar: mem('academic calendar', '2024–25 active'),
  aarav: mate('Aarav', 'AR', 'checks attendance log'),
  diya: mate('Diya', 'DY', 'verifies hostel gate pass'),
  kiran: mate('Kiran', 'KR', 'checks exam cell'),
  meera: mate('Meera', 'MR', 'reviews seed grants'),
  vectorRag: bot('vector rag', 'indexes 817 chunks'),
  bm25Ranker: bot('bm25 ranker', 'matches exact clauses'),
  verifier: bot('guardrail verifier', 'blocks hallucinations'),
  voiceRouter: bot('voice router', 'EN • తెలుగు • हिन्दी'),
  attBrief: mem('Attendance Clause 4.2', 'pinned just now'),
  hostelBrief: mem('Hostel Gate Summary', 'pinned just now'),
  examBrief: mem('Exam Hall Checklist', 'pinned just now'),
  grantBrief: mem('Grant Eligibility', 'pinned just now'),
  ordinancePdf: file('ordinances.pdf', 'official SRM-AP rules'),
  handbookMd: file('student-handbook.md', 'verified hostel & exam FAQ'),
  voicePack: file('multilingual.voice', 'EN / TE / HI cadence'),
  ragSkill: skill('dual-rag skill', 'hybrid vector + BM25'),
  curfewSkill: skill('curfew skill', 'verifies gate pass hours'),
  citeSkill: skill('citation skill', 'pins exact section'),
  grantSkill: skill('grant skill', 'checks R&D eligibility'),
};

export const stories = [
  {
    prompt: 'What is the 75% attendance rule?',
    memories: [T.ordinances, T.condonationLog],
    woven: [T.ordinancePdf, T.ragSkill],
    agents: [T.aarav, T.vectorRag],
    reach: 'Verified Clause 4.2 with {0}; {1} scored chunks.',
    kept: T.attBrief,
    report: rep('Ordinance Brief', 'Sec 4.2 • 98.4% match'),
    reply: [
      'A minimum 75% aggregate attendance is mandatory across lectures and labs.',
      'Condonation up to 10% (65–74%) requires Dean-approved medical proof within 3 days.',
      'Cited from Academic Regulations & Ordinance 2024–2025, Section 4.2.',
    ],
    noticed: 'Students ask about attendance every mid-sem cycle.',
    automation: 'Alert below 78% attendance?',
  },
  {
    prompt: 'Hostel curfew timings?',
    memories: [T.hostelCode, T.attBrief],
    woven: [T.handbookMd, T.curfewSkill],
    agents: [T.diya, T.bm25Ranker],
    reach: 'Checked gate pass rules with {0}; {1} matched Clause 8.1.',
    kept: T.hostelBrief,
    report: rep('Curfew Clause 8.1', '21:00 hrs UG ingress'),
    reply: [
      'Standard hostel entry curfew closes strictly at 9:00 PM for UG residents.',
      'Biometric punch-in past 21:00 hrs requires prior Chief Warden approval.',
      'Verified from SRM AP Hostel Rules & Residence Code, Clause 8.1.',
    ],
    noticed: 'Weekend late-entry checks spike every Friday.',
    automation: 'Remind before 9:00 PM curfew?',
  },
  {
    prompt: 'Exam hall entry policy?',
    memories: [T.examPolicy, T.calendar],
    woven: [T.ordinancePdf, T.citeSkill],
    agents: [T.kiran, T.verifier],
    reach: 'Confirmed seating rules with {0}; {1} checked compliance.',
    kept: T.examBrief,
    report: rep('Exam Guidelines', 'ID + 10 min early'),
    reply: [
      'Students must carry their physical University ID and hall ticket.',
      'Doors seal 10 minutes prior; smartwatches and programmable devices are barred.',
      'Verified against SRM University-AP Controller of Examinations circular.',
    ],
    noticed: 'Exam entry rules peak right before finals week.',
    automation: 'Pin exam hall reminders?',
  },
  {
    prompt: 'Research seed grant rules?',
    memories: [T.seedPolicy, T.calendar],
    woven: [T.handbookMd, T.grantSkill],
    agents: [T.meera, T.voiceRouter],
    reach: 'Checked R&D norms with {0}; {1} prepared bilingual brief.',
    kept: T.grantBrief,
    report: rep('R&D Portal Brief', 'UG/PG travel & seed fund'),
    reply: [
      'UG and PG students can apply for conference travel and prototype seed grants.',
      'Faculty mentor endorsement and budget abstract are required on the R&D portal.',
      'Cited from SRM University-AP Innovation & Seed Grant Guidelines.',
    ],
    noticed: 'Seed grant windows open at the start of each term.',
    automation: 'Watch R&D circular deadlines?',
  },
];

const storyAt = (run) => stories[run % stories.length];

const fill = (template, names) =>
  template
    .split(/(\{\d\})/)
    .filter(Boolean)
    .map((p) => {
      const m = /^\{(\d)\}$/.exec(p);
      return m ? { t: names[+m[1]], b: true } : { t: p };
    });

const rowsFor = (s) => ({
  1: fill('Recalled {0} and {1} from memory.', [s.memories[0].title, s.memories[1].title]),
  2: fill('Wove in {0} and the {1}, held close.', [s.woven[0].title, s.woven[1].title]),
  3: fill(s.reach, [s.agents[0].title, s.agents[1].title]),
  5: fill('Kept {0} in memory and wrote {1}.', [s.kept.title, s.report.title]),
  6: [{ t: s.noticed }],
});

const KIND_TITLE = {
  memory: 'Memory',
  file: 'File',
  skill: 'Skill',
  teammate: 'Advisor',
  subagent: 'Agent',
  report: 'Brief',
};

const KIND_PRESET = {
  memory: 'draw',
  file: 'draw',
  skill: 'auto',
  teammate: 'auto',
  subagent: 'draw',
  report: 'auto',
};

const ROW_ICONS = ['', 'brain', 'sparkles', 'users', '', 'bookmark', 'zap'];
const ROW_PRESET = ['auto', 'draw', 'auto', 'auto', 'auto', 'auto', 'auto'];

/** Split a backend answer into 3 crisp display lines for the liquid reply bubble. */
function splitReplyIntoLines(answerText) {
  const clean = (answerText || '').trim();
  if (!clean) return ['Verified against official SRM University-AP policy documents.', '', ''];
  const parts = clean
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (parts.length >= 3) return [parts[0], parts[1], parts.slice(2).join(' ')];
  if (parts.length === 2) return [parts[0], parts[1], 'Grounded in SRM-AP academic ordinances.'];
  return [clean, 'Grounded via Dual-RAG campus retrieval.', 'Citations pinned in session memory.'];
}

function buildCustomStoryFromQuery(queryText, ragResponse) {
  const base = storyAt(0);
  const topCite = ragResponse?.citations?.[0];
  const pct = ragResponse?.confidence_pct ? `${ragResponse.confidence_pct}% match` : 'Verified clause';
  return {
    ...base,
    prompt: queryText,
    kept: mem(topCite?.section || 'Policy Summary', 'pinned just now'),
    report: rep(topCite?.document || 'SRM-AP Ordinance', pct),
    reply: splitReplyIntoLines(ragResponse?.answer),
    noticed: `Grounded answer (${pct}) stored for follow-up.`,
    automation: 'Monitor updates to this rule?',
  };
}

/* ── Environment Slots ──────────────────────────────────────────────── */

const SLOTS = 18;
const BASE = [
  T.ordinances,
  T.aarav,
  T.condonationLog,
  T.ordinancePdf,
  T.hostelCode,
  T.vectorRag,
  T.ragSkill,
  T.examPolicy,
  T.voicePack,
  T.diya,
  T.seedPolicy,
  T.bm25Ranker,
  T.calendar,
  T.citeSkill,
  T.kiran,
  T.verifier,
  null,
  null,
];
const slotOf = (env, title) => env.findIndex((t) => t?.title === title);

function envFor(played, current, upTo) {
  const env = BASE.slice();
  const born = env.map((t, i) => (t ? i : -1));
  let tick = SLOTS;
  const need = new Set();
  const put = (th) => {
    if (slotOf(env, th.title) >= 0) return;
    let slot = env.findIndex((t) => !t);
    if (slot < 0) {
      const spare = env.map((t, i) => (t && !need.has(t.title) ? i : -1)).filter((i) => i >= 0);
      slot = spare.reduce((a, b) => (born[a] <= born[b] ? a : b));
    }
    env[slot] = th;
    born[slot] = tick++;
  };
  const play = (s, to) => {
    need.clear();
    [...s.memories, ...s.woven, ...s.agents, s.kept, s.report].forEach((t) => need.add(t.title));
    if (to >= 2) [...s.memories, ...s.woven, ...s.agents].forEach(put);
    if (to >= 7) {
      put(s.kept);
      put(s.report);
    }
  };
  played.forEach((p) => play(p.s, p.upTo));
  play(current, upTo);
  return env;
}

const freshBetween = (before, after) =>
  after.map((t, i) => (t && t.title !== before[i]?.title ? i : -1)).filter((i) => i >= 0);

/* ── World State (note: px/py intentionally used so Motion does not snap) ─── */

const cell = (tone, w = 1) => ({ px: 0, py: 0, hw: 0, hh: 0, r: 0, tone, rot: 0, w });
const strand = (tone) => ({ ax: 0, ay: 0, bx: 0, by: 0, r: 0, tone, taper: 0, w: 1 });
const ROWS = 7;
const ORGANISMS = 6;
const RADII = [26, 23, 13, 11, 15, 10];

function createWorld() {
  return {
    env: { free: 1, breath: 0, wobble: 1.2, underline: 1, pulse: 0, contour: 0, panel: 0 },
    A: cell(0),
    B: cell(2),
    O: [cell(0), cell(2), cell(0), cell(2)],
    PL: cell(0),
    PR: cell(2),
    K: [cell(1, 1.4), cell(1, 1.4), cell(1, 1.2), cell(1, 1.2)],
    U: [cell(2), cell(2)],
    Y: cell(3),
    H: [cell(1.6, 1.3), cell(1.6, 1.3)],
    strands: Array.from({ length: 8 }, (_, i) => strand(i > 5 ? 0 : 1)),
    nodes: Array.from({ length: SLOTS }, () => ({
      px: 0,
      py: 0,
      o: 0,
      s: 1,
      t: 1,
      free: 1,
      rip: 1,
      flash: 0,
      busy: 0,
    })),
    rows: Array.from({ length: ROWS }, () => ({ o: 0, dy: 0, p: 0, g: 0 })),
    fold: { o: 0, dy: 0 },
    eyes: Array.from({ length: ORGANISMS }, () => ({ o: 1, lid: 0 })),
    gaze: { px: 0, py: 0, w: 0 },
    lines: { a: 0, b: 0, c: 0, check: 0, typing: 0 },
  };
}

const createRoam = () =>
  RADII.map((r, i) => ({ x: 0, y: 0, vx: 0, vy: 0, tx: 0, ty: 0, wait: 0, r, seed: i * 1.7 }));

function damp(r, tx, ty, smooth, dt) {
  const omega = 2 / smooth;
  const x = omega * dt;
  const ex = 1 / (1 + x + 0.48 * x * x + 0.235 * x * x * x);
  const cx = r.x - tx;
  const cy = r.y - ty;
  const ux = (r.vx + omega * cx) * dt;
  const uy = (r.vy + omega * cy) * dt;
  r.vx = (r.vx - omega * ux) * ex;
  r.vy = (r.vy - omega * uy) * ex;
  r.x = tx + (cx + ux) * ex;
  r.y = ty + (cy + uy) * ex;
}

/* ── Layout Measurement ─────────────────────────────────────────────── */

const clearX = (k) => 50 * k + 6;

function scatter(W, H, k, panel, roomy, head = null) {
  let seed = 11;
  const rnd = () => {
    seed = (seed * 48271) % 2147483647;
    return seed / 2147483647;
  };
  const labelW = roomy ? 150 * k : 0;
  const rowH = roomy ? 62 * k : 44;
  const per = SLOTS / 2;
  const bands = roomy
    ? [
        { x0: 34 * k + labelW, x1: panel.left - 74 * k },
        { x0: panel.right + 74 * k, x1: W - 34 * k - labelW },
      ]
    : [
        { x0: 24, x1: Math.max(24, panel.left - 44) },
        { x0: Math.min(W - 24, panel.right + 44), x1: W - 24 },
      ];
  const y0 = roomy ? 108 * k : 92;
  const y1 = H - (roomy ? 134 * k : 124);
  const rows = Math.max(per, Math.floor((y1 - y0) / rowH));
  const step = (y1 - y0) / rows;
  const slack = Math.max(0, step - rowH);
  const pick = () => {
    const idx = Array.from({ length: rows }, (_, i) => i);
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    return idx.slice(0, per);
  };
  const chosen = [pick(), pick()];
  const pts = [];
  const edge = roomy ? 30 * k : 22;
  for (let i = 0; i < SLOTS; i++) {
    const b = bands[i % 2];
    const row = chosen[i % 2][i >> 1];
    pts.push({
      x: Math.min(W - edge, Math.max(edge, b.x0 + rnd() * (b.x1 - b.x0))),
      y: y0 + row * step + rowH / 2 + rnd() * slack,
    });
  }
  if (head) {
    const hx = roomy ? clearX(k) : 18 + 7 + 6;
    const hy = (roomy ? 28 * k : 18) + 6 * k + 4;
    const hits = (p) =>
      p.y + hy > head.t && p.y - hy < head.b && p.x + hx > head.l && p.x - hx < head.r;
    for (const side of [0, 1]) {
      const b = bands[side];
      const out = side ? head.r + hx : head.l - hx;
      const room = side ? out <= Math.max(b.x0, b.x1) : out >= Math.min(b.x0, b.x1);
      const mine = pts.filter((_, i) => i % 2 === side);
      if (!room && mine.some(hits)) {
        const lo = y0 + rowH / 2;
        const hi = y1 - rowH / 2;
        const top = Math.min(hi, head.b + hy);
        if (hi > lo) mine.forEach((p) => { p.y = top + ((p.y - lo) * (hi - top)) / (hi - lo); });
      }
      mine.forEach((p) => {
        if (hits(p)) p.x = out;
      });
    }
  }
  return pts;
}

function measure(stage, form, panel, rowEls, replyEl, formDy, userOffsets) {
  const s = stage.getBoundingClientRect();
  const f = form.getBoundingClientRect();
  const p = panel.getBoundingClientRect();
  if (!s.width || !f.width || !p.width) return null;
  const W = s.width;
  const H = s.height;
  const cx = f.left - s.left + f.width / 2;
  const cy = f.top - s.top + f.height / 2 - formDy;
  const hw = f.width / 2 + 10;
  const hh = f.height / 2 + 6;
  const k = Math.min(1.8, Math.max(0.62, hw / 290));
  const pl = p.left - s.left;
  const pt = p.top - s.top;
  const pcx = pl + p.width / 2;
  const pcy = pt + p.height / 2;
  const phw = p.width / 2 + 10;
  const phh = p.height / 2 + 8;
  const composerDy = pt + p.height - f.height / 2 - 10 * k - cy;
  const inset = Math.min(90, H * 0.1);
  const bounds = { x0: 40 * k, y0: inset, x1: W - 40 * k, y1: H - inset };
  const place = (x, y) => ({
    x: Math.min(bounds.x1, Math.max(bounds.x0, x)),
    y: Math.min(bounds.y1, Math.max(bounds.y0, y)),
  });
  const endL = { x: cx - hw + hh * 0.3, y: cy };
  const endR = { x: cx + hw - hh * 0.3, y: cy };
  const rows = Array.from({ length: ROWS }, (_, i) => {
    const el = rowEls[i];
    return el
      ? { x: pl + el.offsetLeft + 10, y: pt + el.offsetTop + el.offsetHeight / 2 }
      : { x: pcx, y: pcy };
  });
  const reply = replyEl
    ? {
        x: pl + replyEl.offsetLeft,
        y: pt + replyEl.offsetTop,
        w: replyEl.offsetWidth,
        h: replyEl.offsetHeight,
      }
    : { x: pcx - 60, y: pcy, w: 120, h: 40 };
  const left = pcx - phw;
  const right = pcx + phw;
  const top = pcy - phh;
  const bottom = pcy + phh;
  const roomy = left >= 230 * k && W - right >= 230 * k;
  const hdEl = stage.querySelector('.prompt-headline');
  const hd = hdEl?.getBoundingClientRect();
  const head =
    hd && hd.width
      ? { l: hd.left - s.left, r: hd.right - s.left, t: hd.top - s.top, b: hd.bottom - s.top }
      : null;
  const headFit =
    roomy && hdEl && hd && hd.width
      ? (parseFloat(getComputedStyle(hdEl).fontSize) * (W - 2 * (184 * k + clearX(k)))) / hd.width
      : null;
  const baseSlots = scatter(W, H, k, { left, right }, roomy, head);
  const clampX = roomy ? 34 * k : 24;
  const clampY = 76;
  const cl = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const computeRim = (sl) =>
    sl.x < left || sl.x > right
      ? { x: sl.x < left ? left + 6 : right - 6, y: cl(sl.y, top + 24 * k, bottom - 24 * k) }
      : { x: cl(sl.x, left + 24 * k, right - 24 * k), y: sl.y < pcy ? top + 6 : bottom - 6 };
  const slots = baseSlots.map((p, i) => ({
    x: cl(p.x + (userOffsets?.[i]?.dx ?? 0), clampX, W - clampX),
    y: cl(p.y + (userOffsets?.[i]?.dy ?? 0), clampY, H - 56),
  }));
  const rims = slots.map(computeRim);
  const hx = roomy ? 18 * k : -4;
  const holds = [
    { x: left - hx, y: top + 78 * k },
    { x: right + hx, y: top + 78 * k },
    { x: left - hx, y: top + 150 * k },
    { x: right + hx, y: top + 150 * k },
  ];

  return {
    W,
    H,
    k,
    field: { cx, cy, hw, hh },
    panel: { cx: pcx, cy: pcy, hw: phw, hh: phh, left, right, top, bottom },
    composerDy,
    endL,
    endR,
    bounds,
    docks: [
      endL,
      endR,
      { x: cx - hw * 0.35, y: cy - hh + 3 },
      { x: cx + hw * 0.3, y: cy - hh + 3 },
      { x: cx - hw * 0.05, y: cy + hh - 3 },
      { x: cx + hw * 0.5, y: cy + hh - 3 },
    ],
    rest: [
      place(cx - hw * 0.75, cy - hh - 80 * k),
      place(cx + hw * 0.7, cy + hh + 78 * k),
      place(cx - hw - 150 * k, cy - 40 * k),
      place(cx + hw * 0.25, cy - hh - 150 * k),
      place(cx - hw * 0.3, cy + hh + 140 * k),
      place(cx + hw + 160 * k, cy + 30 * k),
    ],
    slots,
    baseSlots,
    computeRim,
    rims,
    holds,
    roomy,
    rows,
    reply,
    headFit,
  };
}

const at = (p) => ({ px: p.x, py: p.y });
const zero = { hw: 0, hh: 0, r: 0 };
const pocket = (size, k, anchor) => ({
  px: anchor.x,
  py: anchor.y,
  hw: size.w / 2 + 9 * k,
  hh: size.h / 2 + 9 * k,
  r: Math.min(size.h / 2 + 9 * k, 22 * k),
});

function floatPose(w, L, env) {
  w.nodes.forEach((n, i) => {
    Object.assign(n, { ...at(L.slots[i]), o: env[i] ? 1 : 0, s: 1, t: 1, free: 1, rip: 1, flash: 0, busy: 0 });
  });
}

function restPose(w, L, roam, env) {
  const k = L.k;
  Object.assign(w.env, { free: 1, breath: 0, wobble: 1.2, underline: 1, pulse: 0, contour: 0, panel: 0 });
  [w.A, w.B, ...w.O].forEach((c, i) => {
    const r = RADII[i] * k;
    Object.assign(c, { ...at(L.rest[i]), hw: r, hh: r, r, rot: 0 });
    const o = roam[i];
    o.x = L.rest[i].x;
    o.y = L.rest[i].y;
    o.vx = 0;
    o.vy = 0;
    o.r = r;
    o.wait = 0;
    o.tx = o.x;
    o.ty = o.y;
  });
  for (const c of [w.PL, w.PR, ...w.K, ...w.U, w.Y, ...w.H]) {
    Object.assign(c, { px: L.field.cx, py: L.field.cy, ...zero, rot: 0 });
  }
  for (const s of w.strands) {
    Object.assign(s, { ax: L.field.cx, ay: L.field.cy, bx: L.field.cx, by: L.field.cy, r: 0, taper: 0 });
  }
  floatPose(w, L, env);
  for (const r of w.rows) {
    r.o = 0;
    r.dy = 0;
    r.p = 0;
    r.g = 0;
  }
  w.fold.o = 0;
  w.fold.dy = 0;
  for (const e of w.eyes) {
    e.o = 1;
    e.lid = 0;
  }
  Object.assign(w.gaze, { px: L.field.cx, py: L.field.cy, w: 0 });
  Object.assign(w.lines, { a: 0, b: 0, c: 0, check: 0, typing: 0 });
}

function bondedPose(w, L, roam, env) {
  restPose(w, L, roam, env);
  const e = L.field.hh + 3;
  const F = L.field;
  Object.assign(w.env, { free: 0, breath: 1, wobble: 1.5, underline: 0, contour: 0.7 });
  Object.assign(w.A, { ...at(L.endL), hw: e, hh: e, r: e });
  Object.assign(w.B, { ...at(L.endR), hw: e, hh: e, r: e });
  [w.A, w.B, ...w.O].forEach((c, i) => {
    const o = roam[i];
    o.x = L.docks[i].x;
    o.y = L.docks[i].y;
    o.vx = 0;
    o.vy = 0;
    if (i > 1) Object.assign(c, { ...at(L.docks[i]), ...zero });
  });
  const half = (F.cx - L.endL.x) / 2 + 8;
  Object.assign(w.PL, { px: L.endL.x + half, py: F.cy, hw: half, hh: F.hh + 2, r: F.hh + 2 });
  Object.assign(w.PR, { px: L.endR.x - half, py: F.cy, hw: half, hh: F.hh + 2, r: F.hh + 2 });
  w.eyes.forEach((ey, i) => {
    if (i > 0) Object.assign(ey, { o: 0, lid: 1 });
  });
  Object.assign(w.gaze, { px: F.cx, py: F.cy, w: 1 });
}

function docksFor(L, env, s) {
  const used = new Set();
  return s.woven.map((th) => {
    const a = slotOf(env, th.title);
    const sd = a >= 0 && L.slots[a].x >= L.W / 2 ? 1 : 0;
    const i = used.has(sd) ? sd + 2 : sd;
    used.add(sd);
    return L.holds[i];
  });
}

function holdPose(w, L, env, s) {
  const k = L.k;
  const docks = docksFor(L, env, s);
  s.woven.forEach((th, i) => {
    const a = slotOf(env, th.title);
    if (a < 0) return;
    const D = docks[i];
    Object.assign(w.nodes[a], { ...at(D), s: 0.8, t: 0, free: 0 });
    Object.assign(w.H[i], { ...at(D), hw: 26 * k, hh: 24 * k, r: 18 * k, rot: 0 });
  });
}

const headL = (L) => ({ px: L.panel.left + 30 * L.k, py: L.panel.top + 4 * L.k, hw: 22 * L.k, hh: 22 * L.k, r: 22 * L.k });
const headR = (L) => ({ px: L.panel.right - 30 * L.k, py: L.panel.top + 4 * L.k, hw: 20 * L.k, hh: 20 * L.k, r: 20 * L.k });
const bodyL = (L) => ({ px: L.panel.cx - L.panel.hw * 0.22, py: L.panel.cy, hw: L.panel.hw * 0.78, hh: L.panel.hh, r: 30 * L.k });
const bodyR = (L) => ({ px: L.panel.cx + L.panel.hw * 0.22, py: L.panel.cy, hw: L.panel.hw * 0.78, hh: L.panel.hh, r: 30 * L.k });

function panelPose(w, L, roam, upTo, folded, env, s) {
  bondedPose(w, L, roam, env);
  if (upTo > 4) holdPose(w, L, env, s);
  Object.assign(w.env, { panel: 1, contour: 0.3 });
  Object.assign(w.A, headL(L));
  Object.assign(w.B, headR(L));
  Object.assign(w.PL, bodyL(L));
  Object.assign(w.PR, bodyR(L));
  Object.assign(w.gaze, { px: L.panel.cx, py: L.panel.top + 40 * L.k, w: 1 });
  w.rows[0].o = 1;
  w.fold.o = folded ? 1 : 0;
  const done = (i) => {
    const r = w.rows[i];
    r.o = 1;
    r.g = 1;
  };
  if (upTo > 3) done(1);
  if (upTo > 4) done(2);
  if (upTo > 5) done(3);
  if (upTo > 6) {
    w.rows[4].o = 1;
    Object.assign(w.lines, { a: 1, b: 1, c: 1, check: 1 });
  }
  if (upTo > 7) done(5);
  if (upTo > 8) done(6);
}

/* ── Choreography Timelines ─────────────────────────────────────────── */

const flow = [0.6, 0, 0.15, 1];
const settle = [0.4, 0, 0.2, 1];
const haul = [0.65, 0, 0.35, 1];
const pop = [0.34, 1.35, 0.64, 1];
const inOut = 'easeInOut';
const out = 'easeOut';
const lookAt = (w, p, t, d = 0.12) => [w.gaze, { ...at(p), w: 1 }, { duration: d, at: t }];
const home = (w, L, t) => [w.gaze, { px: L.panel.cx, py: L.panel.top + 40 * L.k }, { duration: 0.14, at: t }];
const land = (w, L, i, t) => [
  [w.rows[i], { dy: 6 * L.k, g: 0, p: 0 }, { duration: 0.01, at: 0 }],
  [w.rows[i], { o: 1, dy: 0 }, { duration: 0.14, ease: settle, at: t }],
];
const ripple = (w, i, t) => [
  [w.rows[i], { p: 1 }, { duration: 0.04, at: t }],
  [w.rows[i], { p: 0 }, { duration: 0.16, ease: out, at: t + 0.04 }],
];
const arrive = (w, i, t) => [[w.rows[i], { g: 1 }, { duration: 0.14, ease: pop, at: t }], ...ripple(w, i, t + 0.01)];
const surface = (n, M, t, text = 1) => [
  [n, { ...at(M), o: 0, s: 0.5, t: text, rip: 0, flash: 0, busy: 0 }, { duration: 0.01, at: t }],
  [n, { o: 1, s: 1 }, { duration: 0.16, ease: pop, at: t + 0.01 }],
  [n, { flash: 1 }, { duration: 0.04, at: t + 0.01 }],
  [n, { flash: 0 }, { duration: 0.10, ease: out, at: t + 0.05 }],
  [n, { rip: 1 }, { duration: 0.16, ease: out, at: t + 0.02 }],
];
const widen = (w, t, d = 0.12) => [
  [w.eyes[0], { lid: -0.2 }, { duration: 0.06, at: t }],
  [w.eyes[0], { lid: 0 }, { duration: 0.10, at: t + d }],
];
const blink = (w, t) => [
  [w.eyes[0], { lid: 1 }, { duration: 0.05, at: t }],
  [w.eyes[0], { lid: 0 }, { duration: 0.08, at: t + 0.05 }],
];

function bond(w, L) {
  const e = L.field.hh + 3;
  const F = L.field;
  const half = (F.cx - L.endL.x) / 2 + 8;
  return {
    still: 0.30,
    seq: [
      [w.env, { underline: 3.2 }, { duration: 0.10, ease: out, at: 0 }],
      lookAt(w, { x: F.cx, y: F.cy }, 0.01, 0.10),
      [w.env, { free: 0 }, { duration: 0.06, at: 0.10 }],
      [w.A, { hw: e, hh: e, r: e }, { duration: 0.12, ease: pop, at: 0.10 }],
      [w.B, { hw: e, hh: e, r: e }, { duration: 0.12, ease: pop, at: 0.11 }],
      ...w.O.map((c, i) => [c, zero, { duration: 0.08, at: 0.12 + i * 0.01 }]),
      ...w.eyes.slice(2).map((ey, i) => [ey, { o: 0 }, { duration: 0.06, at: 0.12 + i * 0.01 }]),
      [w.PL, { px: L.endL.x + 2, py: F.cy, hw: 2, hh: F.hh + 2, r: F.hh + 2 }, { duration: 0.01, at: 0.10 }],
      [w.PR, { px: L.endR.x - 2, py: F.cy, hw: 2, hh: F.hh + 2, r: F.hh + 2 }, { duration: 0.01, at: 0.11 }],
      [w.PL, { px: L.endL.x + half, hw: half }, { duration: 0.14, ease: flow, at: 0.11 }],
      [w.PR, { px: L.endR.x - half, hw: half }, { duration: 0.14, ease: flow, at: 0.12 }],
      [w.env, { underline: 0 }, { duration: 0.10, at: 0.12 }],
      [w.eyes[1], { lid: 1 }, { duration: 0.06, at: 0.14 }],
      [w.eyes[1], { o: 0 }, { duration: 0.06, at: 0.18 }],
      [w.PL, { hh: F.hh + 6 }, { duration: 0.05, ease: out, at: 0.21 }],
      [w.PR, { hh: F.hh + 6 }, { duration: 0.05, ease: out, at: 0.22 }],
      [w.PL, { hh: F.hh + 2 }, { duration: 0.06, ease: settle, at: 0.24 }],
      [w.PR, { hh: F.hh + 2 }, { duration: 0.06, ease: settle, at: 0.24 }],
      [w.env, { contour: 0.7 }, { duration: 0.12, at: 0.16 }],
      [w.env, { wobble: 1.5 }, { duration: 0.10, at: 0.18 }],
      [w.env, { breath: 1 }, { duration: 0.08, at: 0.20 }],
    ],
  };
}

function launch(w, L, again, fresh) {
  const k = L.k;
  const [sent, ...rest] = w.rows;
  const arrivals = fresh.flatMap((i, j) => [
    [w.nodes[i], { o: 0, free: 1 }, { duration: 0.01, at: 0 }],
    ...surface(w.nodes[i], L.slots[i], 0.05 + j * 0.03),
  ]);
  if (again) {
    return {
      still: 0.26,
      seq: [
        [rest, { o: 0, g: 0, p: 0 }, { duration: 0.08, at: 0 }],
        [w.lines, { a: 0, b: 0, c: 0, check: 0, typing: 0 }, { duration: 0.08, at: 0 }],
        [sent, { dy: -10 * k, o: 0 }, { duration: 0.08, ease: settle, at: 0 }],
        [w.fold, { o: 0, dy: 6 * k }, { duration: 0.01, at: 0 }],
        [w.fold, { o: 1, dy: 0 }, { duration: 0.12, ease: settle, at: 0.06 }],
        [sent, { dy: 18 * k }, { duration: 0.01, at: 0.10 }],
        [sent, { dy: 0, o: 1 }, { duration: 0.16, ease: settle, at: 0.11 }],
        ...blink(w, 0.08),
        home(w, L, 0.12),
        ...arrivals,
      ],
    };
  }
  return {
    still: 0.28,
    seq: [
      [sent, { dy: 18 * k, o: 0 }, { duration: 0.01, at: 0 }],
      [w.PL, bodyL(L), { duration: 0.24, ease: flow, at: 0.01 }],
      [w.PR, bodyR(L), { duration: 0.24, ease: flow, at: 0.01 }],
      [w.env, { panel: 1 }, { duration: 0.24, ease: flow, at: 0.01 }],
      [w.A, headL(L), { duration: 0.22, ease: flow, at: 0.02 }],
      [w.B, headR(L), { duration: 0.22, ease: flow, at: 0.03 }],
      [w.env, { contour: 0.3 }, { duration: 0.20, at: 0.04 }],
      home(w, L, 0.08),
      [sent, { dy: 0, o: 1 }, { duration: 0.18, ease: settle, at: 0.10 }],
      ...arrivals,
    ],
  };
}

function recall(w, L, sizes, env, s) {
  // Unified fluid ~0.60s cascade: recall memories -> dock skills/files -> reach agents/advisors
  const k = L.k;
  const [S0, S1, S2, S3] = w.strands;
  const [K0, K1, K2, K3] = w.K;
  const [U0, U1] = w.U;
  const [H0, H1] = w.H;
  const memA = slotOf(env, s.memories[0].title);
  const memB = slotOf(env, s.memories[1].title);
  const wovA = slotOf(env, s.woven[0].title);
  const wovB = slotOf(env, s.woven[1].title);
  const agA = slotOf(env, s.agents[0].title);
  const agB = slotOf(env, s.agents[1].title);
  const docks = docksFor(L, env, s);

  const memSeq = (S, K, U, slot, t) => {
    const n = w.nodes[slot];
    const M = L.slots[slot];
    const P = L.rims[slot];
    const row = L.rows[1];
    return [
      lookAt(w, M, t, 0.08),
      [S, { ax: P.x, ay: P.y, bx: P.x, by: P.y, r: 8 * k, taper: 0.35, tone: 1 }, { duration: 0.01, at: t }],
      [S, { bx: M.x, by: M.y }, { duration: 0.10, ease: out, at: t + 0.01 }],
      [n, { flash: 1, s: 1.1 }, { duration: 0.05, at: t + 0.09 }],
      [n, { flash: 0, s: 1 }, { duration: 0.09, ease: out, at: t + 0.14 }],
      [U, { px: M.x, py: M.y, ...zero, r: 5 * k, tone: 1, w: 1.3, rot: 0 }, { duration: 0.01, at: t + 0.11 }],
      [U, { hw: 6 * k, hh: 6 * k }, { duration: 0.04, at: t + 0.12 }],
      [U, { px: row.x, py: row.y }, { duration: 0.11, ease: inOut, at: t + 0.14 }],
      [U, zero, { duration: 0.04, at: t + 0.24 }],
      [S, { bx: P.x, by: P.y, taper: 0.9 }, { duration: 0.09, ease: inOut, at: t + 0.15 }],
      [S, { r: 0 }, { duration: 0.04, at: t + 0.23 }],
      [K, zero, { duration: 0.01, at: t + 0.22 }],
    ];
  };

  const holdSeq = (S, Hc, slot, D, t) => {
    const n = w.nodes[slot];
    const M = L.slots[slot];
    const P = L.rims[slot];
    const pk = pocket(sizes[slot], k, M);
    return [
      [S, { ax: P.x, ay: P.y, bx: P.x, by: P.y, r: 7 * k, taper: 0.35, tone: 1.6 }, { duration: 0.01, at: t }],
      [S, { bx: M.x, by: M.y }, { duration: 0.09, ease: out, at: t + 0.01 }],
      [n, { free: 0, t: 0, s: 0.8 }, { duration: 0.10, ease: haul, at: t + 0.08 }],
      [n, { px: D.x, py: D.y }, { duration: 0.14, ease: haul, at: t + 0.09 }],
      [S, { bx: D.x, by: D.y }, { duration: 0.14, ease: haul, at: t + 0.09 }],
      [Hc, { px: D.x, py: D.y, hw: pk.hw * 0.8, hh: pk.hh * 0.8, r: pk.r, tone: 1.6, w: 1.3, rot: 0 }, { duration: 0.06, at: t + 0.20 }],
      [S, { bx: P.x, by: P.y, taper: 0.9 }, { duration: 0.07, ease: inOut, at: t + 0.23 }],
      [S, { r: 0 }, { duration: 0.04, at: t + 0.29 }],
    ];
  };

  const agentSlotA = agA < 0 ? 1 : agA;
  const agentSlotB = agB < 0 ? 5 : agB;
  const nodeA = w.nodes[agentSlotA];
  const nodeB = w.nodes[agentSlotB];

  return {
    still: 0.58,
    seq: [
      ...memSeq(S0, K0, U0, memA < 0 ? 0 : memA, 0),
      ...memSeq(S1, K1, U1, memB < 0 ? 2 : memB, 0.04),
      ...land(w, L, 1, 0.10),
      ...arrive(w, 1, 0.16),

      ...holdSeq(S2, H0, wovA < 0 ? 3 : wovA, docks[0], 0.16),
      ...holdSeq(S3, H1, wovB < 0 ? 6 : wovB, docks[1], 0.20),
      ...land(w, L, 2, 0.26),
      ...arrive(w, 2, 0.32),

      [nodeA, { rip: 0, flash: 0.8, busy: 1 }, { duration: 0.04, at: 0.36 }],
      [nodeA, { rip: 1, flash: 0, busy: 0 }, { duration: 0.18, ease: out, at: 0.40 }],
      [nodeB, { rip: 0, flash: 0.8, busy: 1 }, { duration: 0.04, at: 0.39 }],
      [nodeB, { rip: 1, flash: 0, busy: 0 }, { duration: 0.18, ease: out, at: 0.43 }],
      [K2, zero, { duration: 0.01, at: 0.55 }],
      [K3, zero, { duration: 0.01, at: 0.55 }],
      ...land(w, L, 3, 0.38),
      ...arrive(w, 3, 0.44),
      ...widen(w, 0.18, 0.24),
      home(w, L, 0.48),
    ],
  };
}

function prepare(w, L, sizes, env, s) {
  const k = L.k;
  const [S0, S1] = w.strands;
  const [K0, K1] = w.K;
  const [U0, U1] = w.U;
  const [H0, H1] = w.H;
  const row = L.rows[2];
  const one = (S, K, U, Hc, slot, D, t) => {
    const n = w.nodes[slot];
    const M = L.slots[slot];
    const P = L.rims[slot];
    const pk = pocket(sizes[slot], k, M);
    return [
      lookAt(w, M, t, 0.07),
      [S, { ax: P.x, ay: P.y, bx: P.x, by: P.y, r: 8 * k, taper: 0.35, tone: 1.6 }, { duration: 0.01, at: t }],
      [S, { bx: M.x, by: M.y }, { duration: 0.08, ease: out, at: t + 0.01 }],
      [n, { free: 0 }, { duration: 0.04, at: t + 0.05 }],
      [K, { px: M.x, py: M.y, ...zero, r: pk.r, tone: 1.6, w: 1.3, rot: 0 }, { duration: 0.01, at: t + 0.07 }],
      [n, { flash: 1 }, { duration: 0.04, at: t + 0.07 }],
      [n, { flash: 0 }, { duration: 0.08, ease: out, at: t + 0.10 }],
      [n, { t: 0 }, { duration: 0.06, at: t + 0.09 }],
      [[n, K], { px: D.x, py: D.y }, { duration: 0.11, ease: haul, at: t + 0.09 }],
      [n, { s: 0.8 }, { duration: 0.11, ease: haul, at: t + 0.09 }],
      [K, { hw: pk.hw * 0.8, hh: pk.hh * 0.8 }, { duration: 0.11, ease: haul, at: t + 0.09 }],
      [S, { bx: D.x, by: D.y }, { duration: 0.11, ease: haul, at: t + 0.09 }],
      [Hc, { px: D.x, py: D.y, hw: pk.hw * 0.8, hh: pk.hh * 0.8, r: pk.r, tone: 1.6, w: 1.3, rot: 0 }, { duration: 0.01, at: t + 0.19 }],
      [K, zero, { duration: 0.01, at: t + 0.20 }],
      [S, { bx: P.x, by: P.y, taper: 0.9 }, { duration: 0.05, ease: inOut, at: t + 0.20 }],
      [S, { r: 0 }, { duration: 0.03, at: t + 0.23 }],
      [U, { px: D.x, py: D.y, ...zero, r: 5 * k, tone: 1.6, w: 1.3, rot: 0 }, { duration: 0.01, at: t + 0.16 }],
      [U, { hw: 6 * k, hh: 6 * k }, { duration: 0.04, at: t + 0.17 }],
      [U, { px: row.x, py: row.y }, { duration: 0.07, ease: inOut, at: t + 0.18 }],
      [U, zero, { duration: 0.03, at: t + 0.24 }],
      [w.env, { pulse: 1 }, { duration: 0.04, at: t + 0.19 }],
      [w.env, { pulse: 0 }, { duration: 0.07, at: t + 0.22 }],
    ];
  };
  const a = slotOf(env, s.woven[0].title);
  const b = slotOf(env, s.woven[1].title);
  const docks = docksFor(L, env, s);
  return {
    still: 0.26,
    seq: [
      ...one(S0, K0, U0, H0, a < 0 ? 3 : a, docks[0], 0),
      ...one(S1, K1, U1, H1, b < 0 ? 6 : b, docks[1], 0.03),
      ...land(w, L, 2, 0.08),
      ...arrive(w, 2, 0.14),
      home(w, L, 0.18),
    ],
  };
}

function reach(w, L, sizes, env, s) {
  const a0 = slotOf(env, s.agents[0].title);
  const b0 = slotOf(env, s.agents[1].title);
  const a = a0 < 0 ? 1 : a0;
  const b = b0 < 0 ? 5 : b0;
  const others = env.map((t, i) => (t?.kind === 'subagent' && i !== b ? i : -1)).filter((i) => i >= 0);
  const inform = others.flatMap((i, j) => {
    const n = w.nodes[i];
    const t = 0.08 + j * 0.025;
    return [
      [n, { rip: 0, flash: 0.7 }, { duration: 0.01, at: t }],
      [n, { rip: 1 }, { duration: 0.14, ease: out, at: t + 0.01 }],
      [n, { flash: 0 }, { duration: 0.10, ease: out, at: t + 0.04 }],
      [n, { busy: 1 }, { duration: 0.04, at: t + 0.02 }],
      [n, { busy: 0 }, { duration: 0.06, at: t + 0.16 }],
    ];
  });
  const k = L.k;
  const [S0, S1] = w.strands;
  const [K0, K1, K2] = w.K;
  const [U0, U1] = w.U;
  const row = L.rows[3];
  const one = (S, U, K, slot, t) => {
    const n = w.nodes[slot];
    const T_pt = L.slots[slot];
    const Q = L.rims[slot];
    const pk = pocket(sizes[slot], k, T_pt);
    return [
      lookAt(w, T_pt, t, 0.06),
      [S, { ax: Q.x, ay: Q.y, bx: Q.x, by: Q.y, r: 8 * k, taper: 0.3, tone: 2 }, { duration: 0.01, at: t }],
      [S, { bx: T_pt.x, by: T_pt.y }, { duration: 0.08, ease: out, at: t + 0.01 }],
      [n, { free: 0 }, { duration: 0.04, at: t + 0.05 }],
      [U, { px: pk.px, py: pk.py, ...zero, r: pk.r, tone: 2, rot: 0 }, { duration: 0.01, at: t + 0.06 }],
      [U, { hw: pk.hw, hh: pk.hh }, { duration: 0.06, ease: out, at: t + 0.07 }],
      [K, { px: row.x, py: row.y, hw: 7 * k, hh: 7 * k, r: 7 * k, tone: 0, w: 1.4 }, { duration: 0.01, at: t + 0.07 }],
      [K, at(T_pt), { duration: 0.08, ease: inOut, at: t + 0.08 }],
      [K, zero, { duration: 0.04, at: t + 0.16 }],
      [n, { s: 1.15 }, { duration: 0.05, ease: out, at: t + 0.14 }],
      [n, { s: 1 }, { duration: 0.07, at: t + 0.19 }],
      [U, zero, { duration: 0.05, at: t + 0.19 }],
      [S, { bx: Q.x, by: Q.y, taper: 0.9 }, { duration: 0.06, ease: inOut, at: t + 0.19 }],
      [S, { r: 0 }, { duration: 0.04, at: t + 0.24 }],
      [n, { free: 1 }, { duration: 0.06, at: t + 0.20 }],
    ];
  };
  return {
    still: 0.26,
    seq: [
      ...one(S0, U0, K0, a, 0),
      ...one(S1, U1, K1, b, 0.03),
      ...inform,
      ...land(w, L, 3, 0.06),
      ...arrive(w, 3, 0.12),
      [w.eyes[1], { o: 1, lid: 0 }, { duration: 0.08, at: 0.04 }],
      [w.eyes[1], { o: 0 }, { duration: 0.08, at: 0.20 }],
      [K2, zero, { duration: 0.01, at: 0.22 }],
      home(w, L, 0.20),
    ],
  };
}

function check(w, L) {
  const k = L.k;
  const [K0] = w.K;
  const R = L.reply;
  return {
    still: 0.65,
    seq: [
      [w.rows[4], { dy: 6 * k }, { duration: 0.01, at: 0 }],
      [w.rows[4], { o: 1, dy: 0 }, { duration: 0.16, ease: settle, at: 0 }],
      [w.lines, { typing: 1 }, { duration: 0.08, at: 0.02 }],
      [w.eyes[0], { lid: 0.3 }, { duration: 0.08, at: 0.04 }],
      lookAt(w, { x: R.x + R.w / 2, y: R.y + R.h / 2 }, 0.04, 0.12),
      [w.lines, { typing: 0 }, { duration: 0.10, at: 0.14 }],
      [w.eyes[0], { lid: 0 }, { duration: 0.10, at: 0.16 }],
      [w.lines, { a: 1 }, { duration: 0.14, ease: out, at: 0.14 }],
      [w.lines, { b: 1 }, { duration: 0.16, ease: out, at: 0.24 }],
      [w.lines, { c: 1 }, { duration: 0.16, ease: out, at: 0.34 }],
      [K0, { px: R.x + R.w - 8, py: R.y + R.h + 2, ...zero, tone: 1, w: 1.4, rot: 0 }, { duration: 0.01, at: 0.45 }],
      [K0, { hw: 6 * k, hh: 6 * k, r: 6 * k }, { duration: 0.06, at: 0.46 }],
      [K0, { px: R.x + 8 }, { duration: 0.20, ease: inOut, at: 0.50 }],
      [K0, zero, { duration: 0.06, at: 0.68 }],
      [w.lines, { check: 1 }, { duration: 0.14, at: 0.64 }],
      ...blink(w, 0.66),
      home(w, L, 0.72),
    ],
  };
}

function keep(w, L, env, s) {
  const k = L.k;
  const [S0, S1] = w.strands;
  const [K0, K1] = w.K;
  const R = L.reply;
  const row = L.rows[5];
  const a0 = slotOf(env, s.kept.title);
  const b0 = slotOf(env, s.report.title);
  const a = a0 < 0 ? SLOTS - 2 : a0;
  const b = b0 < 0 ? SLOTS - 1 : b0;
  const nA = w.nodes[a];
  const nB = w.nodes[b];
  const MA = L.slots[a];
  const PA = L.rims[a];
  const MB = L.slots[b];
  const PB = L.rims[b];
  return {
    still: 0.50,
    seq: [
      [nA, { ...at(MA), o: 0, s: 0.4, t: 0, free: 0, rip: 1, flash: 0, busy: 0 }, { duration: 0.01, at: 0 }],
      [nB, { ...at(MB), o: 0, s: 0.4, t: 0, free: 0, rip: 1, flash: 0, busy: 0 }, { duration: 0.01, at: 0 }],
      [K0, { px: R.x + R.w * 0.4, py: R.y + R.h * 0.55, ...zero, tone: 1, w: 1.5, rot: 0 }, { duration: 0.01, at: 0 }],
      [K0, { hw: 7 * k, hh: 7 * k, r: 7 * k }, { duration: 0.06, at: 0.02 }],
      [K0, { px: row.x, py: row.y }, { duration: 0.12, ease: inOut, at: 0.06 }],
      ...land(w, L, 5, 0.12),
      ...arrive(w, 5, 0.18),
      [K1, { px: row.x, py: row.y, ...zero, tone: 3, w: 1.5, rot: 0 }, { duration: 0.01, at: 0.18 }],
      [K1, { hw: 7 * k, hh: 7 * k, r: 7 * k }, { duration: 0.06, at: 0.19 }],
      [S1, { ax: PA.x, ay: PA.y, bx: PA.x, by: PA.y, r: 9 * k, taper: 0.3, tone: 1 }, { duration: 0.01, at: 0.20 }],
      [S1, { bx: MA.x, by: MA.y }, { duration: 0.14, ease: out, at: 0.21 }],
      [K0, at(MA), { duration: 0.14, ease: out, at: 0.22 }],
      [S0, { ax: PB.x, ay: PB.y, bx: PB.x, by: PB.y, r: 9 * k, taper: 0.3, tone: 3 }, { duration: 0.01, at: 0.22 }],
      [S0, { bx: MB.x, by: MB.y }, { duration: 0.14, ease: out, at: 0.23 }],
      [K1, at(MB), { duration: 0.14, ease: out, at: 0.24 }],
      [K0, { hw: 0, hh: 0 }, { duration: 0.08, at: 0.36 }],
      ...surface(nA, MA, 0.34, 0),
      [nA, { t: 1 }, { duration: 0.10, at: 0.40 }],
      [K1, { hw: 0, hh: 0 }, { duration: 0.08, at: 0.38 }],
      ...surface(nB, MB, 0.36, 0),
      [nB, { t: 1 }, { duration: 0.10, at: 0.42 }],
      [S1, { bx: PA.x, by: PA.y, taper: 0.95 }, { duration: 0.10, ease: inOut, at: 0.42 }],
      [S1, { r: 0 }, { duration: 0.05, at: 0.50 }],
      [S0, { bx: PB.x, by: PB.y, taper: 0.95 }, { duration: 0.10, ease: inOut, at: 0.43 }],
      [S0, { r: 0 }, { duration: 0.05, at: 0.51 }],
      [nA, { free: 1 }, { duration: 0.10, at: 0.46 }],
      [nB, { free: 1 }, { duration: 0.10, at: 0.47 }],
      home(w, L, 0.48),
    ],
  };
}

function notice(w, L) {
  const k = L.k;
  const [K0, K1, K2] = w.K;
  const Y = w.Y;
  const row = L.rows[6];
  const y = L.panel.bottom - 9 * k;
  return {
    still: 0.45,
    seq: [
      ...[1, 2, 3, 5].flatMap((i, j) => ripple(w, i, 0.02 + j * 0.04)),
      [K0, { px: L.panel.cx, py: y, ...zero, r: 5 * k, tone: 3, w: 1.6, rot: 0 }, { duration: 0.01, at: 0.02 }],
      [K0, { hw: 5 * k, hh: 5 * k }, { duration: 0.06, ease: out, at: 0.03 }],
      [K0, { px: row.x, py: row.y, hw: 6 * k, hh: 6 * k, r: 6 * k }, { duration: 0.12, ease: inOut, at: 0.10 }],
      [[K1, K2], zero, { duration: 0.05, at: 0.12 }],
      [Y, { px: L.panel.right + 2, py: row.y, ...zero, r: 16 * k, tone: 3, rot: 0 }, { duration: 0.01, at: 0.18 }],
      [Y, { hw: 16 * k, hh: 12 * k }, { duration: 0.12, ease: out, at: 0.20 }],
      [K0, zero, { duration: 0.06, at: 0.22 }],
      ...land(w, L, 6, 0.16),
      ...arrive(w, 6, 0.22),
      [Y, { hw: 0, hh: 0, px: L.panel.right - 8 }, { duration: 0.14, ease: inOut, at: 0.44 }],
      home(w, L, 0.48),
    ],
  };
}

function release(w, L, env, s) {
  return {
    still: 0.22,
    seq: s.woven.flatMap((th, i) => {
      const a = slotOf(env, th.title);
      if (a < 0) return [];
      const n = w.nodes[a];
      const M = L.slots[a];
      return [
        [w.H[i], zero, { duration: 0.12, at: 0.02 + i * 0.03 }],
        [n, { px: M.x, py: M.y, s: 1 }, { duration: 0.16, ease: pop, at: 0.04 + i * 0.03 }],
        [n, { t: 1 }, { duration: 0.10, at: 0.14 + i * 0.03 }],
        [n, { free: 1 }, { duration: 0.12, at: 0.12 + i * 0.03 }],
      ];
    }),
  };
}

const LANDED = { 3: 0.14, 4: 0.10, 5: 0.08, 6: 0, 7: 0.14, 8: 0.18 };

function buildBeat(beat, w, L, storyObj, sizes, again, env, fresh) {
  switch (beat) {
    case 1:
      return bond(w, L);
    case 2:
      return launch(w, L, again, fresh);
    case 3:
      return recall(w, L, sizes, env, storyObj);
    case 4:
      return prepare(w, L, sizes, env, storyObj);
    case 5:
      return reach(w, L, sizes, env, storyObj);
    case 6:
      return check(w, L);
    case 7:
      return keep(w, L, env, storyObj);
    case 8:
      return notice(w, L);
    case LAST:
      return release(w, L, env, storyObj);
    default:
      return null;
  }
}

/* ── Main Interactive Component ─────────────────────────────────────── */

const UiContext = React.createContext(1);

function ownsKeys(stage, target) {
  const host = stage?.closest('[data-slot=prompt-bond]') ?? stage;
  return !target || target === document.body || target === document.documentElement || !host || host.contains(target);
}

function PromptBondImpl({ moving, quiet }) {
  const [beat, setBeat] = React.useState(0);
  const [prompt, setPrompt] = React.useState('');
  const [sent, setSent] = React.useState('');
  const [run, setRun] = React.useState(0);
  const [customStory, setCustomStory] = React.useState(null);
  const [folds, setFolds] = React.useState([]);
  const [noted, setNoted] = React.useState(false);
  const [stopped, setStopped] = React.useState(false);
  const [stoppedAt, setStoppedAt] = React.useState(0);
  const [compact, setCompact] = React.useState(false);
  const [checkOn, setCheckOn] = React.useState(false);
  const [glyphOn, setGlyphOn] = React.useState(() => Array(ROWS).fill(false));
  const [picked, setPicked] = React.useState(null);
  const [ready, setReady] = React.useState(0);
  const [draggingSlot, setDraggingSlot] = React.useState(-1);
  const [streamedWords, setStreamedWords] = React.useState(Infinity);
  const [backendReady, setBackendReady] = React.useState(true);

  const glyphRef = React.useRef(Array(ROWS).fill(false));
  const storyMap = React.useRef(new Map());
  const userOffsets = React.useRef(Array.from({ length: SLOTS }, () => ({ dx: 0, dy: 0 })));
  const dragRef = React.useRef({ index: -1, pointerId: null, startX: 0, startY: 0, origX: 0, origY: 0 });
  const queryRunId = React.useRef(0);
  const pendingQuery = React.useRef({ id: 0, done: true });
  const input = React.useRef(null);
  const form = React.useRef(null);
  const stage = React.useRef(null);
  const panel = React.useRef(null);
  const membrane = React.useRef(null);
  const eyeRefs = React.useRef([]);
  const foldEl = React.useRef(null);
  const nodeRefs = React.useRef([]);
  const rowRefs = React.useRef([]);
  const reply = React.useRef(null);

  const world = React.useRef(createWorld());
  const roam = React.useRef(createRoam());
  const layout = React.useRef(null);
  const capture = React.useRef(null);
  const formDy = React.useRef(0);
  const reached = React.useRef(0);
  const pending = React.useRef(null);
  const controls = React.useRef(null);
  const generation = React.useRef(0);
  const clock_ = React.useRef(0);
  const pointer = React.useRef(null);
  const checkRef = React.useRef(false);
  const typing = React.useRef(null);
  const typed = React.useRef(false);
  const idle = React.useRef(null);
  const scene = React.useRef({
    cells: Array.from({ length: 17 }, () => ({ x: 0, y: 0, hw: 0, hh: 0, r: 0, tone: 0, rot: 0, w: 1 })),
    strands: Array.from({ length: 8 }, () => ({ ax: 0, ay: 0, bx: 0, by: 0, r: 0, tone: 0, taper: 0, w: 1 })),
  });

  const { inView } = useMotionVisibility(stage);
  const bonded = beat > 0;
  const story = customStory ?? storyAt(run);
  const lastFold = folds[folds.length - 1];
  const upTo = beat === LAST && stopped ? stoppedAt : beat;

  const played = React.useMemo(
    () =>
      folds.flatMap((f) => {
        const s = storyMap.current.get(f.prompt) ?? stories.find((x) => x.prompt === f.prompt);
        return s ? [{ s, upTo: f.kept ? LAST : 2 }] : [];
      }),
    [folds]
  );

  const env = React.useMemo(() => envFor(played, story, upTo), [played, story, upTo]);
  const fresh = React.useMemo(
    () => (beat === 2 ? freshBetween(envFor(played, story, 1), env) : []),
    [played, story, env, beat]
  );

  const state = React.useRef({ moving, quiet, beat, prompt, run, sent, stopped, folded: folds.length > 0, env, story, inView });
  React.useLayoutEffect(() => {
    state.current = { moving, quiet, beat, prompt, run, sent, stopped, folded: folds.length > 0, env, story, inView };
  }, [moving, quiet, beat, prompt, run, sent, stopped, folds.length, env, story, inView]);

  const prevEnv = React.useRef(env);
  const [lively, setLively] = React.useState(-1);
  React.useEffect(() => {
    if (!moving || quiet) return;
    let off = 0;
    const id = window.setInterval(() => {
      const alive = state.current.env.map((t, i) => (t ? i : -1)).filter((i) => i >= 0);
      setLively(alive[Math.floor(Math.random() * alive.length)] ?? -1);
      off = window.setTimeout(() => setLively(-1), 1300);
    }, 2400);
    return () => {
      window.clearInterval(id);
      window.clearTimeout(off);
    };
  }, [moving, quiet]);

  const startRef = React.useRef(() => {});

  const stepRoam = React.useCallback((i, dt, L) => {
    const R = roam.current;
    const r = R[i];
    const k = L.k;
    const F = L.field;
    const cap = capture.current;
    if (cap) {
      const tc = clock_.current - cap.t0;
      const dock = L.docks[i];
      const from = cap.from[i];
      const startAt = 0.04 + i * 0.015;
      if (tc >= 0.34) {
        r.x = dock.x;
        r.y = dock.y;
        r.vx = 0;
        r.vy = 0;
        return;
      }
      if (tc < startAt) {
        const dx = dock.x - from.x;
        const dy = dock.y - from.y;
        const d = Math.hypot(dx, dy) || 1;
        const pull = (i < 2 ? 16 : 8) * k;
        damp(r, from.x - (dx / d) * pull, from.y - (dy / d) * pull, 0.06, dt);
      } else {
        damp(r, dock.x, dock.y, 0.065, dt);
      }
      return;
    }
    r.wait -= dt;
    let dx = r.tx - r.x;
    let dy = r.ty - r.y;
    let d = Math.hypot(dx, dy);
    if (r.wait <= 0 || d < 18 * k) {
      const b = L.bounds;
      if (Math.random() < 0.4) {
        const a = Math.random() * Math.PI * 2;
        r.tx = F.cx + Math.cos(a) * (F.hw + 70 * k + Math.random() * 90 * k);
        r.ty = F.cy + Math.sin(a) * (F.hh + 60 * k + Math.random() * 70 * k);
      } else {
        r.tx = b.x0 + Math.random() * (b.x1 - b.x0);
        r.ty = b.y0 + Math.random() * (b.y1 - b.y0);
      }
      r.tx = Math.min(b.x1, Math.max(b.x0, r.tx));
      r.ty = Math.min(b.y1, Math.max(b.y0, r.ty));
      r.wait = 2.5 + Math.random() * 4;
      dx = r.tx - r.x;
      dy = r.ty - r.y;
      d = Math.hypot(dx, dy) || 1;
    }
    const maxS = (i < 2 ? 36 : 48) * k * (0.85 + (0.3 * ((i * 7) % 5)) / 5);
    const maxF = (i < 2 ? 60 : 80) * k;
    const arr = Math.min(1, d / (140 * k));
    let fx = (dx / d) * maxS * arr - r.vx;
    let fy = (dy / d) * maxS * arr - r.vy;
    const fm = Math.hypot(fx, fy);
    if (fm > maxF) {
      fx *= maxF / fm;
      fy *= maxF / fm;
    }
    for (let j = 0; j < ORGANISMS; j++) {
      if (j === i) continue;
      const ex = r.x - R[j].x;
      const ey = r.y - R[j].y;
      const dd = Math.hypot(ex, ey) || 1;
      const minD = r.r + R[j].r + 30 * k;
      if (dd < minD) {
        fx += (ex / dd) * (minD - dd) * 4;
        fy += (ey / dd) * (minD - dd) * 4;
      }
    }
    const kx = F.hw + 30 * k - Math.abs(r.x - F.cx);
    const ky = F.hh + 26 * k - Math.abs(r.y - F.cy);
    if (kx > 0 && ky > 0) {
      if (kx < ky) fx += Math.sign(r.x - F.cx || 1) * kx * 6;
      else fy += Math.sign(r.y - F.cy || 1) * ky * 6;
    }
    const b = L.bounds;
    if (r.x < b.x0) fx += (b.x0 - r.x) * 5;
    if (r.x > b.x1) fx += (b.x1 - r.x) * 5;
    if (r.y < b.y0) fy += (b.y0 - r.y) * 5;
    if (r.y > b.y1) fy += (b.y1 - r.y) * 5;
    r.vx += fx * dt;
    r.vy += fy * dt;
    r.x += r.vx * dt;
    r.y += r.vy * dt;
  }, []);

  const paint = React.useCallback(
    (delta) => {
      const w = world.current;
      const L = layout.current;
      const m = membrane.current;
      if (!L || !m) return;
      const { moving: live, quiet: still } = state.current;
      const dt = live && !still ? Math.min(delta, 40) / 1000 : 0;
      clock_.current += dt;
      const t = clock_.current;
      const k = L.k;
      const f = w.env.free;
      const p = pointer.current;
      const R = roam.current;
      if (f > 0) for (let i = 0; i < ORGANISMS; i++) stepRoam(i, dt, L);

      const ty = typing.current;
      if (ty) {
        const per = ty.fast ? 0.09 / Math.max(ty.text.length, 1) : 0.045;
        const n = Math.min(ty.text.length, Math.floor((t - ty.at) / per));
        if (n !== ty.n) {
          ty.n = n;
          setPrompt(ty.text.slice(0, n));
        }
        if (n === ty.text.length && t - ty.at > per * n + (ty.fast ? 0.02 : 0.25)) {
          typing.current = null;
          startRef.current();
        }
      }

      const breath = 1 + w.env.breath * 0.012 * Math.sin(t * 1.9);
      const pulse = w.env.pulse * 3 * k;
      const outCells = scene.current.cells;
      const put = (i, c, x = c.px, y = c.py, hw = c.hw, hh = c.hh, r = c.r, rot = c.rot) => {
        const o = outCells[i];
        o.x = x;
        o.y = y;
        o.hw = hw;
        o.hh = hh;
        o.r = r;
        o.tone = c.tone;
        o.rot = rot;
        o.w = c.w;
      };
      const lean = (r) => {
        if (!p || f <= 0 || capture.current) return { x: 0, y: 0 };
        const dx = p.x - r.x;
        const dy = p.y - r.y;
        const d = Math.hypot(dx, dy);
        if (d > 150 * k || d < 1) return { x: 0, y: 0 };
        const a = (1 - d / (150 * k)) * 9 * k * f;
        return { x: (dx / d) * a, y: (dy / d) * a };
      };
      const pos = [];
      [w.A, w.B, ...w.O].forEach((c, i) => {
        const r = R[i];
        const sp = Math.hypot(r.vx, r.vy);
        const e = Math.min(0.32, sp / (110 * k));
        const ang = sp > 1 ? Math.atan2(r.vy, r.vx) : 0;
        const l = lean(r);
        const bob = Math.sin(t * 1.1 + r.seed) * 3 * k;
        const x = c.px + (r.x + l.x - c.px) * f;
        const y = c.py + (r.y + l.y + bob - c.py) * f;
        const hw = (c.hw + (r.r * (1 + e) - c.hw) * f) * breath;
        const hh = (c.hh + (r.r * (1 - e * 0.5) - c.hh) * f) * breath;
        const rr = c.r + (r.r - c.r) * f;
        pos[i] = { x, y };
        put(i, c, x, y, hw, hh, rr, f > 0 ? ang : c.rot);
      });
      put(6, w.PL, w.PL.px, w.PL.py, w.PL.hw, w.PL.hh * breath + pulse);
      put(7, w.PR, w.PR.px, w.PR.py, w.PR.hw, w.PR.hh * breath + pulse);
      w.K.forEach((c, i) => put(8 + i, c));
      w.U.forEach((c, i) => put(12 + i, c));
      put(14, w.Y);
      w.H.forEach((c, i) => put(15 + i, c));

      const strands = scene.current.strands;
      w.strands.forEach((s, i) => {
        Object.assign(strands[i], s);
      });
      const probe = (i, host, target, phase) => {
        const s = strands[6 + i];
        const amt = (capture.current ? 0 : f) * Math.pow(Math.max(0, Math.sin(t * 0.8 + phase)), 3);
        const dx = target.x - host.x;
        const dy = target.y - host.y;
        const d = Math.hypot(dx, dy) || 1;
        s.ax = host.x;
        s.ay = host.y;
        s.bx = host.x + (dx / d) * 46 * k * amt;
        s.by = host.y + (dy / d) * 46 * k * amt;
        s.r = 9 * k * amt;
        s.taper = 0.7;
        s.tone = i ? 2 : 0;
        s.w = 1;
      };
      probe(0, pos[0], { x: L.endL.x + 40 * k, y: L.field.cy }, 0);
      probe(1, pos[1], { x: L.endR.x - 40 * k, y: L.field.cy }, 2.4);

      m.draw({
        cells: outCells,
        strands,
        blend: 24 * k + 4,
        wobble: still ? 0 : w.env.wobble,
        contour: w.env.contour,
        time: t,
      });

      const gazeTo = (from) => {
        let tx;
        let ty_g;
        if (w.gaze.w > 0.5) {
          tx = w.gaze.px;
          ty_g = w.gaze.py;
        } else if (p) {
          tx = p.x;
          ty_g = p.y;
        } else {
          tx = L.field.cx;
          ty_g = L.field.cy;
        }
        const dx = tx - from.x;
        const dy = ty_g - from.y;
        const d = Math.hypot(dx, dy) || 1;
        const a = Math.min(1, d / 80) * 3.5 * k;
        return { x: (dx / d) * a, y: (dy / d) * a };
      };
      w.eyes.forEach((e, i) => {
        const el = eyeRefs.current[i];
        if (!el) return;
        const g = gazeTo(pos[i]);
        el.style.transform = `translate(${(pos[i].x + g.x).toFixed(1)}px,${(pos[i].y + g.y - 2 * k).toFixed(1)}px)`;
        el.style.opacity = String(e.o);
        el.style.setProperty('--lid', e.lid.toFixed(3));
      });

      const changedSides = nodeRefs.current.map((el, i) => {
        if (!el) return null;
        const side = L.slots[i].x < L.W / 2 ? 'left' : 'right';
        if (el.dataset.side === side) return null;
        el.dataset.side = side;
        return el;
      });
      const origins = changedSides.map((el) => {
        const g = el?.querySelector('.thing-shape');
        return g ? g.offsetLeft + g.offsetWidth / 2 : null;
      });
      changedSides.forEach((el, i) => {
        const gx = origins[i];
        if (el && gx !== null) {
          el.dataset.gx = gx.toFixed(1);
          el.style.transformOrigin = `${gx.toFixed(1)}px 50%`;
        }
      });

      w.nodes.forEach((n, i) => {
        const el = nodeRefs.current[i];
        if (!el) return;
        const isDragged = dragRef.current.index === i;
        const d = (still || isDragged ? 0 : n.free) * (L.roomy ? 1 : 0.6);
        let ox = (Math.sin(t * 0.5 + i * 1.3) * 13 + Math.sin(t * 0.21 + i * 0.7) * 7) * k * d * (L.roomy ? 1 : 0.35);
        let oy = (Math.cos(t * 0.38 + i * 0.9) * 4 + Math.cos(t * 0.17 + i) * 2) * k * d;
        // Subtle fluid drift away from hovered cursor
        if (p && d > 0) {
          const pdx = n.px - p.x;
          const pdy = n.py - p.y;
          const dist = Math.hypot(pdx, pdy);
          if (dist < 110 * k && dist > 1) {
            const push = (1 - dist / (110 * k)) * 16 * k * d;
            ox += (pdx / dist) * push;
            oy += (pdy / dist) * push;
          }
        }
        const rot = isDragged ? 0 : Math.sin(t * 0.3 + i) * 4 * d;
        const scaleVal = isDragged ? 1.08 : n.s;
        el.style.transform = `translate(${(n.px + ox).toFixed(1)}px,${(n.py + oy).toFixed(1)}px) translate(${-(el.dataset.gx ?? 0)}px,-50%) rotate(${rot.toFixed(2)}deg) scale(${scaleVal.toFixed(3)})`;
        el.style.opacity = String(n.o);
        const st = el.style;
        st.setProperty('--t', n.t.toFixed(3));
        st.setProperty('--rip', n.rip.toFixed(3));
        st.setProperty('--flash', n.flash.toFixed(3));
        st.setProperty('--busy', n.busy.toFixed(3));
        st.setProperty('--free', n.free.toFixed(2));
      });

      if (state.current.beat === 2 && w.rows[0].o > 0.05 && state.current.prompt) setPrompt('');
      if (pending.current && w.rows[0].o < 0.05) {
        setSent(pending.current);
        pending.current = null;
      }

      w.rows.forEach((r, i) => {
        const el = rowRefs.current[i];
        if (!el) return;
        el.style.opacity = String(r.o);
        el.style.setProperty('--dy', `${r.dy.toFixed(1)}px`);
        el.style.setProperty('--p', r.p.toFixed(3));
        el.style.setProperty('--g', r.g.toFixed(3));
        const on = r.g > 0.4;
        if (glyphRef.current[i] !== on) {
          glyphRef.current[i] = on;
          setGlyphOn((prev) => {
            const next = [...prev];
            next[i] = on;
            return next;
          });
        }
        const hidden = r.o < 0.5;
        if (el.inert !== hidden) {
          el.inert = hidden;
          el.setAttribute('aria-hidden', hidden ? 'true' : 'false');
        }
      });

      if (foldEl.current) {
        foldEl.current.style.opacity = String(w.fold.o);
        foldEl.current.style.transform = `translateY(${w.fold.dy.toFixed(1)}px)`;
      }

      if (reply.current) {
        const el = reply.current;
        el.style.setProperty('--la', String(w.lines.a));
        el.style.setProperty('--lb', String(w.lines.b));
        el.style.setProperty('--lc', String(w.lines.c));
        el.style.setProperty('--check', String(w.lines.check));
        el.style.setProperty('--typing', String(w.lines.typing));
        const on = w.lines.check > 0.5;
        if (on !== checkRef.current) {
          checkRef.current = on;
          setCheckOn(on);
        }
      }

      if (form.current) {
        const dy = w.env.panel * L.composerDy;
        formDy.current = dy;
        form.current.style.transform = `translateY(${dy.toFixed(1)}px)`;
        form.current.style.setProperty('--line', w.env.underline.toFixed(3));
      }

      if (panel.current) {
        const el = panel.current;
        const open = w.env.panel > 0.5;
        el.style.opacity = String(w.env.panel);
        if ((el.dataset.open === 'true') !== open) {
          el.dataset.open = open ? 'true' : 'false';
          el.inert = !open;
        }
      }
    },
    [stepRoam]
  );

  const paintSoon = React.useCallback(
    (frames = 4) => {
      let left = frames;
      const tick = () => {
        paint(0);
        if (--left <= 0) cancelFrame(tick);
      };
      frame.postRender(tick, true);
    },
    [paint]
  );

  React.useEffect(() => {
    const tick = ({ delta }) => paint(delta);
    if (moving && !quiet) {
      frame.postRender(tick, true);
      return () => cancelFrame(tick);
    }
    paintSoon();
  }, [moving, quiet, paint, paintSoon, beat, ready]);

  const relayout = React.useCallback(() => {
    if (!stage.current || !form.current || !panel.current) return;
    const L = measure(stage.current, form.current, panel.current, rowRefs.current, reply.current, formDy.current, userOffsets.current);
    if (!L) return;
    const first = !layout.current;
    layout.current = L;
    setCompact(!L.roomy);
    if (L.headFit) stage.current.style.setProperty('--headline-fit', `${L.headFit.toFixed(1)}px`);
    else stage.current.style.removeProperty('--headline-fit');

    const w = world.current;
    const { beat: b, stopped: st, folded, env: ev, story: activeStory } = state.current;
    if (b === 0) restPose(w, L, roam.current, ev);
    else if (b === 1) bondedPose(w, L, roam.current, ev);
    else panelPose(w, L, roam.current, b === LAST && st ? reached.current : b, folded, ev, activeStory);
    if (first || b > 0) setReady((v) => v + 1);
  }, []);

  React.useEffect(() => {
    const cap = stage.current?.querySelector('.prompt-caption');
    if (!cap || typeof ResizeObserver === 'undefined') return;
    let h = cap.getBoundingClientRect().height;
    const ro = new ResizeObserver(() => {
      const n = cap.getBoundingClientRect().height;
      if (Math.abs(n - h) < 0.5) return;
      h = n;
      relayout();
    });
    ro.observe(cap);
    return () => ro.disconnect();
  }, [relayout]);

  React.useEffect(() => {
    const hd = stage.current?.querySelector('.prompt-headline');
    if (!hd || typeof ResizeObserver === 'undefined') return;
    let size = getComputedStyle(hd).fontSize;
    let live = true;
    const ro = new ResizeObserver(() => {
      const n = getComputedStyle(hd).fontSize;
      if (n === size) return;
      size = n;
      relayout();
    });
    ro.observe(hd);
    document.fonts?.ready.then(() => {
      if (live) relayout();
    });
    return () => {
      live = false;
      ro.disconnect();
    };
  }, [relayout]);

  React.useLayoutEffect(() => {
    if (!folds.length || !stage.current || !form.current || !panel.current) return;
    const L = measure(stage.current, form.current, panel.current, rowRefs.current, reply.current, formDy.current, userOffsets.current);
    if (L) layout.current = L;
  }, [folds.length]);

  React.useEffect(() => {
    const L = layout.current;
    const w = world.current;
    controls.current?.stop();
    controls.current = null;
    if (!L) return;
    if (beat === 1) {
      if (!capture.current) capture.current = { t0: clock_.current, from: roam.current.map((r) => ({ x: r.x, y: r.y })) };
      [w.A, w.B, ...w.O].forEach((c, i) => Object.assign(c, at(L.docks[i])));
      if (quiet || !moving) {
        roam.current.forEach((r, i) => {
          r.x = L.docks[i].x;
          r.y = L.docks[i].y;
          r.vx = 0;
          r.vy = 0;
        });
      }
    } else {
      capture.current = null;
    }

    const dimensions = nodeRefs.current.map((el) => {
      const g = el?.querySelector('.thing-shape');
      const wShape = g?.offsetWidth ?? 30;
      const hShape = g?.offsetHeight ?? 30;
      return { w: wShape, h: hShape, gx: g ? g.offsetLeft + wShape / 2 : wShape / 2 };
    });
    const sizes = dimensions.map(({ w: width, h: height, gx }, i) => {
      const el = nodeRefs.current[i];
      if (el) {
        el.dataset.gx = gx.toFixed(1);
        el.style.transformOrigin = `${gx.toFixed(1)}px 50%`;
      }
      return { w: width, h: height };
    });

    env.forEach((th, i) => {
      if (th?.title !== prevEnv.current[i]?.title) w.nodes[i].o = th && beat !== 2 && beat !== 7 ? 1 : 0;
    });
    prevEnv.current = env;

    const built = buildBeat(beat, w, L, story, sizes, folds.length > 0, env, fresh);
    if (beat === LAST) {
      panelPose(w, L, roam.current, stopped ? reached.current : LAST, folds.length > 0, env, story);
    }
    if (!built) {
      if (beat === 0) restPose(w, L, roam.current, env);
      return;
    }
    const own = ++generation.current;
    let cancelled = false;
    const c = animate(built.seq, { defaultTransition: { ease: 'easeInOut' } });
    controls.current = c;
    if (quiet || !moving) {
      c.pause();
      c.time = quiet ? built.still : 0;
    }
    c.finished.then(
      () => {
        if (cancelled || generation.current !== own || !state.current.moving || state.current.quiet) return;
        c.complete();
        // Beat 3 plays the unified Recall + Weave + Verify cascade and streams the reply directly at Beat 6
        if (beat === 3) {
          setBeat(6);
        } else if (beat !== 6) {
          setBeat((b) => Math.min(LAST, b + 1));
        }
      },
      () => {}
    );
    return () => {
      cancelled = true;
      if (controls.current === c) {
        c.stop();
        controls.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [beat, ready, quiet, run, customStory]);

  /* Progressive word-by-word streaming during Beat 6 once backend / RAG resolves */
  const fullReplyText = React.useMemo(() => story.reply.filter(Boolean).join(' '), [story.reply]);
  const replyWords = React.useMemo(() => fullReplyText.split(/\s+/).filter(Boolean), [fullReplyText]);

  React.useEffect(() => {
    if (beat !== 6) {
      setStreamedWords(Infinity);
      return;
    }
    if (quiet || !moving) {
      setStreamedWords(replyWords.length);
      return;
    }
    if (!backendReady) {
      setStreamedWords(0);
      return;
    }

    let count = 0;
    setStreamedWords(0);
    const total = replyWords.length;
    const stepMs = Math.max(12, Math.min(26, Math.round(620 / Math.max(total, 1))));
    let advanceTimer = 0;

    const timer = window.setInterval(() => {
      count += 1;
      setStreamedWords(count);
      if (count >= total) {
        window.clearInterval(timer);
        if (reply.current) {
          reply.current.style.setProperty('--typing', '0');
          reply.current.style.setProperty('--check', '1');
        }
        world.current.lines.typing = 0;
        world.current.lines.check = 1;
        setCheckOn(true);
        advanceTimer = window.setTimeout(() => {
          if (state.current.beat === 6 && state.current.moving && !state.current.quiet) {
            setBeat(7);
          }
        }, 200);
      }
    }, stepMs);

    return () => {
      window.clearInterval(timer);
      if (advanceTimer) window.clearTimeout(advanceTimer);
    };
  }, [beat, backendReady, replyWords.length, moving, quiet]);

  React.useEffect(() => {
    const c = controls.current;
    if (!c || quiet) return;
    if (moving) c.play();
    else c.pause();
  }, [moving, quiet]);

  const nextPrompt = () => storyAt(state.current.beat === 0 ? 0 : state.current.run + 1).prompt;
  const typeThenStart = React.useCallback((text, fast) => {
    if (state.current.quiet || !state.current.moving) {
      setPrompt(text);
      typing.current = null;
      window.setTimeout(() => startRef.current(), 60);
      return;
    }
    typing.current = { text, at: clock_.current, fast, n: 0 };
  }, []);

  const start = React.useCallback(() => {
    const { beat: b, prompt: text, quiet: still, moving: live } = state.current;
    if (b !== 0 && b !== LAST) return;
    if (typing.current) {
      const ty = typing.current;
      typing.current = null;
      setPrompt(ty.text);
      window.setTimeout(() => startRef.current(), 40);
      return;
    }
    if (!text.trim()) {
      typeThenStart(nextPrompt(), true);
      return;
    }
    const trimmed = text.trim();
    const partial = !typed.current ? stories.find((s) => s.prompt.startsWith(trimmed) && s.prompt !== trimmed) : undefined;
    if (partial) {
      typeThenStart(partial.prompt, true);
      return;
    }
    typed.current = false;
    setNoted(false);
    setPicked(null);
    input.current?.blur();

    const chosen = stories.findIndex((s) => s.prompt === trimmed);
    const activeRunId = ++queryRunId.current;
    pendingQuery.current = { id: activeRunId, done: false };
    setBackendReady(false);

    if (chosen >= 0) {
      setCustomStory(null);
      storyMap.current.set(trimmed, stories[chosen]);
    } else {
      const seed = storyAt(state.current.run + 1);
      const placeholder = { ...seed, prompt: trimmed };
      storyMap.current.set(trimmed, placeholder);
      setCustomStory(placeholder);
    }

    const hasExplicitBackend = Boolean((import.meta.env.VITE_BACKEND_URL || '').trim());
    if (chosen >= 0 && !hasExplicitBackend) {
      pendingQuery.current = { id: activeRunId, done: true };
      setBackendReady(true);
    } else {
      // Collect live backend answer in parallel while the ~1.2s liquid animations run
      queryKnowledge(trimmed, 'en')
        .then((ragRes) => {
          if (queryRunId.current !== activeRunId) return;
          if (chosen < 0) {
            const resolved = buildCustomStoryFromQuery(trimmed, ragRes);
            storyMap.current.set(trimmed, resolved);
            setCustomStory(resolved);
          } else if (ragRes?.answer && !ragRes.knowledge_version?.includes('fallback')) {
            const resolved = { ...buildCustomStoryFromQuery(trimmed, ragRes), ...stories[chosen], reply: splitReplyIntoLines(ragRes.answer) };
            storyMap.current.set(trimmed, resolved);
            setCustomStory(resolved);
          }
        })
        .catch(() => {})
        .finally(() => {
          if (queryRunId.current === activeRunId) {
            pendingQuery.current = { id: activeRunId, done: true };
            setBackendReady(true);
          }
        });
    }

    if (b === 0) {
      if (chosen >= 0) setRun(chosen);
      setSent(trimmed);
      setBeat(1);
      return;
    }

    const previous = state.current.story;
    setFolds((f) => [...f, { prompt: state.current.sent, kept: state.current.stopped ? '' : previous.kept.title }].slice(-3));
    if (still || !live) setSent(trimmed);
    else pending.current = trimmed;
    setStopped(false);
    setRun((r) => (chosen >= 0 ? chosen : r + 1));
    setBeat(2);
  }, [typeThenStart]);

  React.useLayoutEffect(() => {
    startRef.current = start;
  }, [start]);

  const stop = (e) => {
    e.preventDefault();
    const b = state.current.beat;
    if (b < 2 || b >= LAST) return;
    const landed = LANDED[b] !== undefined && (controls.current?.time ?? 0) >= LANDED[b];
    reached.current = landed ? b + 1 : b;
    setStoppedAt(reached.current);
    setStopped(true);
    controls.current?.complete();
    setBeat(LAST);
  };

  React.useEffect(() => {
    const onEnter = (e) => {
      if (e.key !== 'Enter' || e.isComposing || e.defaultPrevented || !state.current.inView) return;
      const target = e.target;
      if (
        target !== input.current &&
        target.closest('input,button,a,textarea,[role=button],[role=switch],[contenteditable]')
      ) {
        return;
      }
      if (!ownsKeys(stage.current, target)) return;
      if (state.current.beat !== 0 && state.current.beat !== LAST) return;
      e.preventDefault();
      start();
    };
    window.addEventListener('keydown', onEnter);
    return () => window.removeEventListener('keydown', onEnter);
  }, [start]);

  React.useEffect(() => {
    if (!moving || quiet || (beat !== 0 && beat !== LAST)) return;
    const clear = () => {
      if (idle.current !== null) {
        window.clearTimeout(idle.current);
        idle.current = null;
      }
    };
    const arm = () => {
      clear();
      idle.current = window.setTimeout(() => {
        idle.current = null;
        if (typed.current || typing.current || state.current.prompt.trim()) return;
        typeThenStart(nextPrompt(), false);
      }, IDLE_MS);
    };
    const activity = (e) => {
      if (typing.current && !(e.type === 'keydown' && e.key === 'Enter')) {
        typing.current = null;
        if (!typed.current) setPrompt('');
      }
      arm();
    };
    window.addEventListener('keydown', activity, true);
    window.addEventListener('pointerdown', activity, true);
    arm();
    return () => {
      clear();
      window.removeEventListener('keydown', activity, true);
      window.removeEventListener('pointerdown', activity, true);
    };
  }, [moving, quiet, beat, typeThenStart]);

  const next = () => {
    controls.current?.complete();
    setBeat((b) => (b === 3 ? 6 : Math.min(LAST, b + 1)));
  };
  const back = () => {
    controls.current?.complete();
    setBeat((b) => (b === 6 ? 3 : Math.max(1, b - 1)));
  };
  const acceptSuggestion = () => {
    setNoted(true);
    const c = controls.current;
    if (c && c.time < 0.44) c.time = 0.44;
    if (!moving || quiet) paintSoon();
  };
  const pick = (text) => {
    typing.current = null;
    typed.current = false;
    setPicked(text);
    setPrompt(text);
    window.setTimeout(() => startRef.current(), 0);
  };
  const onPointer = (e) => {
    const s = stage.current?.getBoundingClientRect();
    if (!s) return;
    pointer.current = { x: e.clientX - s.left, y: e.clientY - s.top };
  };

  const onThingPointerDown = (i, e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const L = layout.current;
    if (!L || !L.slots[i]) return;
    e.stopPropagation();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    dragRef.current = {
      index: i,
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      origX: L.slots[i].x,
      origY: L.slots[i].y,
    };
    setDraggingSlot(i);
  };

  const onThingPointerMove = (i, e) => {
    const dr = dragRef.current;
    if (dr.index !== i || dr.pointerId !== e.pointerId) return;
    const L = layout.current;
    if (!L) return;
    e.stopPropagation();
    const clampX = L.roomy ? 34 * L.k : 24;
    const nextX = Math.min(L.W - clampX, Math.max(clampX, dr.origX + (e.clientX - dr.startX)));
    const nextY = Math.min(L.H - 56, Math.max(76, dr.origY + (e.clientY - dr.startY)));
    L.slots[i] = { x: nextX, y: nextY };
    L.rims[i] = L.computeRim(L.slots[i]);
    if (L.baseSlots?.[i]) {
      userOffsets.current[i] = {
        dx: nextX - L.baseSlots[i].x,
        dy: nextY - L.baseSlots[i].y,
      };
    }
    world.current.nodes[i].px = nextX;
    world.current.nodes[i].py = nextY;
    paintSoon(1);
  };

  const onThingPointerUp = (i, e) => {
    if (dragRef.current.index !== i) return;
    e.stopPropagation();
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture?.(e.pointerId);
    }
    dragRef.current = { index: -1, pointerId: null, startX: 0, startY: 0, origX: 0, origY: 0 };
    setDraggingSlot(-1);
  };

  const rows = rowsFor(story);
  const ui = React.useContext(UiContext);
  const cue =
    beat === 8 && noted
      ? 'Noted. NEXi will keep this rule pinned.'
      : beat === LAST && stopped
      ? 'Stopped. Ready whenever you are.'
      : beats[beat].cue;
  const composing = beat === 0 || beat === LAST;
  const working = bonded && !composing;
  const suggestions = beat === 0 ? stories.slice(0, 3).map((s) => s.prompt) : beat === LAST ? [storyAt(run + 1).prompt] : [];

  React.useEffect(() => {
    if (composing && matchMedia('(hover:hover) and (pointer:fine)').matches) {
      requestAnimationFrame(() => {
        if (ownsKeys(stage.current, document.activeElement)) input.current?.focus({ preventScroll: true });
      });
    }
  }, [composing]);

  const renderParts = (ps) => (
    <span className="chat-row-text">
      {ps.map((p, j) => (p.b ? <b key={j}>{p.t}</b> : <span key={j}>{p.t}</span>))}
    </span>
  );

  return (
    <div
      className="prompt-story"
      ref={stage}
      data-beat={beat}
      data-bonded={bonded}
      data-moving={moving}
      data-quiet={quiet}
      data-compact={compact}
      onPointerMove={onPointer}
      onPointerLeave={() => {
        pointer.current = null;
      }}
    >
      <Membrane ref={membrane} className="prompt-membrane" style={{ position: 'absolute' }} onMeasure={relayout} />

      <div className="stage-layer" aria-hidden="true">
        {RADII.map((_, i) => (
          <span key={i} className="eyes" data-small={i > 1} ref={(el) => { eyeRefs.current[i] = el; }}>
            <i />
            <i />
          </span>
        ))}
        {env.map((th, i) => {
          const kind = th?.kind ?? 'memory';
          return (
            <span
              key={i}
              ref={(el) => {
                nodeRefs.current[i] = el;
              }}
              className="thing"
              data-kind={kind}
              data-empty={!th}
              data-dragging={draggingSlot === i || undefined}
              style={{ '--i': i }}
              onPointerDown={(e) => onThingPointerDown(i, e)}
              onPointerMove={(e) => onThingPointerMove(i, e)}
              onPointerUp={(e) => onThingPointerUp(i, e)}
              onPointerCancel={(e) => onThingPointerUp(i, e)}
              title={th ? `Drag ${th.title}` : undefined}
            >
              <span className="thing-shape">
                <i className="thing-ring" />
                <i className="thing-flash" />
                {th?.initials ? (
                  <b>{th.initials}</b>
                ) : (
                  <AnimatedIcon name={th?.icon ?? 'brain'} preset={KIND_PRESET[kind]} active={lively === i} size="sm" />
                )}
                <span className="thing-busy">
                  <i />
                  <i />
                  <i />
                </span>
              </span>
              <span className="thing-label">
                <em>{KIND_TITLE[kind]}</em>
                <b>{th?.title ?? ''}</b>
                <small>{th?.sub ?? ''}</small>
              </span>
            </span>
          );
        })}
      </div>

      <div className="prompt-title">
        <div className="prompt-headline" role="heading" aria-level={1}>
          <VariableProximity
            className="headline-part headline-one"
            text="Every question."
            radius={Math.round(160 * ui)}
            fromWeight={620}
            toWeight={800}
            paused={!moving}
          />
          <VariableProximity
            className="headline-part headline-two"
            text="Grounded & alive."
            radius={Math.round(160 * ui)}
            fromWeight={340}
            toWeight={700}
            paused={!moving}
          />
        </div>
      </div>

      <div className="prompt-theatre" role="group" aria-label="An illustrative campus prompt lifecycle">
        <div className="chat-panel" ref={panel} data-open="false" inert>
          {lastFold && (
            <div className="chat-fold" ref={foldEl}>
              <span className="chat-fold-prompt">› {lastFold.prompt}</span>
              {lastFold.kept && (
                <span className="chat-fold-kept">
                  <AnimatedIcon name="bookmark" size="sm" />
                  {lastFold.kept}
                </span>
              )}
              {folds.length > 1 && <span className="chat-fold-more">+{folds.length - 1} earlier</span>}
            </div>
          )}

          <div className="chat-sent" ref={(el) => { rowRefs.current[0] = el; }}>
            <BubbleMe className="chat-bubble chat-bubble-me">{sent}</BubbleMe>
          </div>

          <ul className="chat-work">
            {[1, 2, 3].map((i) => (
              <li
                key={i}
                className="chat-row"
                data-tone={['memory', 'prepare', 'reach'][i - 1]}
                ref={(el) => {
                  rowRefs.current[i] = el;
                }}
              >
                <span className="chat-row-glyph">
                  <AnimatedIcon name={ROW_ICONS[i]} preset={ROW_PRESET[i]} active={glyphOn[i]} size="sm" />
                </span>
                {renderParts(rows[i])}
              </li>
            ))}
          </ul>

          <div className="chat-reply" ref={(el) => { rowRefs.current[4] = el; }}>
            <span className="chat-glyph" aria-hidden="true" />
            <div className="chat-bubble chat-bubble-reply" ref={reply}>
              <span className="chat-typing" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              <p className="reply-text">
                {beat === 6 ? (
                  backendReady ? (
                    <span className="reply-line" style={{ opacity: 1, transform: 'none' }}>
                      {replyWords.slice(0, streamedWords).join(' ')}
                    </span>
                  ) : (
                    <span className="reply-line" style={{ opacity: 0 }}>
                      {' '}
                    </span>
                  )
                ) : (
                  story.reply.map((line, j) => (
                    <span key={j} className="reply-line">
                      {line}
                      {j < 2 ? ' ' : ''}
                    </span>
                  ))
                )}
              </p>
              <span className="response-check">
                <AnimatedIcon name="check" preset="draw" active={checkOn} size="sm" />
              </span>
            </div>
          </div>

          <ul className="chat-work">
            <li className="chat-row" data-tone="kept" ref={(el) => { rowRefs.current[5] = el; }}>
              <span className="chat-row-glyph">
                <AnimatedIcon name="bookmark" preset={ROW_PRESET[5]} active={glyphOn[5]} size="sm" />
              </span>
              {renderParts(rows[5])}
            </li>
            <li className="chat-row chat-row-action" data-tone="automation" ref={(el) => { rowRefs.current[6] = el; }}>
              <span className="chat-row-glyph">
                <AnimatedIcon name={ROW_ICONS[6]} preset={ROW_PRESET[6]} active={glyphOn[6]} size="sm" />
              </span>
              {renderParts(rows[6])}
              <Button className="bud-button" onClick={acceptSuggestion} disabled={noted}>
                {noted && <AnimatedIcon name="check" preset="auto" active size="sm" />}
                {noted ? 'Alert pinned' : story.automation}
              </Button>
            </li>
          </ul>
        </div>

        <form
          className="living-prompt"
          ref={form}
          data-has-text={composing && prompt.trim().length > 0}
          onSubmit={(e) => {
            e.preventDefault();
            start();
          }}
        >
          <span className="prompt-prefix" aria-hidden="true">
            ›
          </span>
          <InputControl
            ref={input}
            aria-label="Ask SRM University-AP policy"
            value={prompt}
            maxLength={80}
            placeholder={beat === 0 ? 'Ask SRM-AP…' : beat === LAST ? 'Next question…' : undefined}
            readOnly={!composing}
            onChange={(e) => {
              typed.current = e.target.value.length > 0;
              setPrompt(e.target.value);
            }}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing && e.key === 'Enter') e.preventDefault();
            }}
          />
          <Button
            type={working ? 'button' : 'submit'}
            className="prompt-send"
            data-state={working ? 'stop' : 'send'}
            disabled={beat === 1}
            onClick={working ? stop : undefined}
            aria-label={working ? 'Stop working' : beat === LAST ? 'Ask another question' : 'Start the bond'}
          >
            <span className="send-glyph">
              <AnimatedIcon name="arrow-right" size="sm" />
            </span>
            <span className="stop-glyph">
              <i />
            </span>
          </Button>
        </form>
      </div>

      <div className="prompt-caption">
        {suggestions.length > 0 && (
          <div className="prompt-thoughts" role="group" aria-label="Questions to try">
            <span className="thoughts-label">{beat === 0 ? 'or pick a policy' : 'next'}</span>
            {suggestions.map((s, i) => (
              <Button
                key={s}
                className="thought"
                style={{ '--i': i }}
                data-picked={picked === s}
                onClick={() => pick(s)}
              >
                <i className="thought-tail" aria-hidden="true">
                  <b />
                  <b />
                </i>
                {s}
              </Button>
            ))}
          </div>
        )}
        <TextReveal as="p" text={cue} stagger={24} duration={440} aria-live="polite" aria-atomic="true" />
        {beat === 0 ? (
          <Button className="enter-invitation" onClick={start}>
            Press <kbd>Enter ↵</kbd>
          </Button>
        ) : beat === LAST ? (
          <p className="again-hint">
            Type another policy question and press <kbd>Enter ↵</kbd>
          </p>
        ) : (
          <div className="lifecycle-progress" aria-label={`Prompt lifecycle: ${beats[beat].label}`}>
            {beats.slice(1, LAST).map((b, i) => (
              <span key={b.label} data-complete={beat > i + 1} data-current={beat === i + 1} title={b.label} />
            ))}
          </div>
        )}
        {bonded && beat < LAST && (
          <div className="lifecycle-steps">
            <Button className="lifecycle-step" onClick={back} disabled={beat <= 1} aria-label="Previous lifecycle step">
              <span aria-hidden="true">←</span> Back
            </Button>
            <Button className="lifecycle-step" onClick={next} aria-label="Next lifecycle step">
              Next <span aria-hidden="true">→</span>
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}

export function PromptBond(props) {
  return <PromptBondImpl {...props} />;
}

/* ── Scene Shell ────────────────────────────────────────────────────── */

const sceneUi = (w, h) => (w <= 700 ? 1 : Math.min(1.8, Math.max(w <= 1024 ? 0.9 : 0.8, Math.min(w / 1440, h / 900))));

export function PromptBondScene({ className, children, ...props }) {
  const host = React.useRef(null);
  const { enabled, inView } = useMotionVisibility(host);
  const [mode, setMode] = React.useState('light');
  const [ui, setUi] = React.useState(null);
  const moving = enabled && inView;

  React.useLayoutEffect(() => {
    const el = host.current;
    if (!el) return;
    let last = 0;
    const fit = () => {
      const next = sceneUi(el.clientWidth, el.clientHeight);
      el.style.setProperty('--ui', next.toFixed(3));
      if (Math.abs(next - last) > 0.005) {
        last = next;
        setUi(next);
      }
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  React.useLayoutEffect(() => {
    const el = host.current;
    if (!el) return;
    const root = document.documentElement;
    const read = () => {
      setMode(el.closest('.dark') || root.dataset.mode === 'dark' ? 'dark' : 'light');
    };
    read();
    const observer = new MutationObserver(read);
    for (let node = el.parentElement; node; node = node.parentElement) {
      observer.observe(node, { attributes: true, attributeFilter: ['class', 'data-mode'] });
    }
    return () => observer.disconnect();
  }, []);

  return (
    <div {...props} ref={host} data-slot="prompt-bond" className={cn('bond-scene', className)}>
      <div className="bond-demo" data-moving={moving}>
        <BondField mode={mode} moving={moving} />
        {ui !== null && (
          <UiContext.Provider value={ui}>
            <PromptBond moving={moving} active={moving} quiet={!enabled} />
          </UiContext.Provider>
        )}
        {children}
      </div>
    </div>
  );
}
