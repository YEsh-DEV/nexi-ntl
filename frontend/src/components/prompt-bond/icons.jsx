import React from 'react';
import { animate } from 'motion';
import { cn, useMotionVisibility } from './controls';

const geometry = {
  brain: [
    'M12 18V5',
    'M15 13a4.17 4.17 0 0 1-3-4 4.17 4.17 0 0 1-3 4',
    'M17.598 6.5A3 3 0 1 0 12 5a3 3 0 1 0-5.598 1.5',
    'M17.997 5.125a4 4 0 0 1 2.526 5.77',
    'M18 18a4 4 0 0 0 2-7.464',
    'M19.967 17.483A4 4 0 1 1 12 18a4 4 0 1 1-7.967-.517',
    'M6 18a4 4 0 0 1-2-7.464',
    'M6.003 5.125a4 4 0 0 0-2.526 5.77',
  ],
  bot: [
    'M12 8V4H8',
    ['rect', { width: '16', height: '12', x: '4', y: '8', rx: '2' }],
    'M2 14h2',
    'M20 14h2',
    'M15 13v2',
    'M9 13v2',
  ],
  file: ['M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z', 'M14 3v5h5'],
  'file-text': [
    'M6 22a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h8a2.4 2.4 0 0 1 1.704.706l3.588 3.588A2.4 2.4 0 0 1 20 8v12a2 2 0 0 1-2 2z',
    'M14 2v5a1 1 0 0 0 1 1h5',
    'M10 9H8',
    'M16 13H8',
    'M16 17H8',
  ],
  sparkles: [
    'M11.017 2.814a1 1 0 0 1 1.966 0l1.051 5.558a2 2 0 0 0 1.594 1.594l5.558 1.051a1 1 0 0 1 0 1.966l-5.558 1.051a2 2 0 0 0-1.594 1.594l-1.051 5.558a1 1 0 0 1-1.966 0l-1.051-5.558a2 2 0 0 0-1.594-1.594l-5.558-1.051a1 1 0 0 1 0-1.966l5.558-1.051a2 2 0 0 0 1.594-1.594z',
    'M20 2v4',
    'M22 4h-4',
    ['circle', { cx: '4', cy: '20', r: '2' }],
  ],
  users: [
    'M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2',
    'M16 3.128a4 4 0 0 1 0 7.744',
    'M22 21v-2a4 4 0 0 0-3-3.87',
    ['circle', { cx: '9', cy: '7', r: '4' }],
  ],
  bookmark: [
    'M17 3a2 2 0 0 1 2 2v15a1 1 0 0 1-1.496.868l-4.512-2.578a2 2 0 0 0-1.984 0l-4.512 2.578A1 1 0 0 1 5 20V5a2 2 0 0 1 2-2z',
  ],
  zap: [
    'M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z',
  ],
  check: ['M20 6 9 17l-5-5'],
  play: ['M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z'],
  pause: [
    ['rect', { x: '14', y: '3', width: '5', height: '18', rx: '1' }],
    ['rect', { x: '5', y: '3', width: '5', height: '18', rx: '1' }],
  ],
  'arrow-right': ['M5 12h14', 'm12 5 7 7-7 7'],
};

const recipes = {
  'file-text': [
    { parts: [2], trace: true },
    { parts: [3], trace: true, delay: 0.1 },
    { parts: [4], trace: true, delay: 0.2 },
  ],
  sparkles: [
    { parts: [1, 2], scale: [0.2, 0.2], pivot: [20, 4] },
    { parts: [3], scale: [0.18, 0.18], pivot: [4, 20], delay: 0.18 },
  ],
  users: [{ parts: [1, 2], move: [1, 0] }],
  bookmark: [{ parts: 'glyph', move: [0, 1.5] }],
  zap: [{ parts: [0], trace: true }],
  check: [{ parts: [0], trace: true }],
  play: [{ parts: 'glyph', move: [1.4, 0], scale: [-0.07, -0.07] }],
  pause: [
    { parts: [0], move: [-1.2, 0] },
    { parts: [1], move: [1.2, 0] },
  ],
  'arrow-right': [{ parts: 'glyph', move: [2.5, 0] }],
};

function recipeFrame(motions, p) {
  const frame = {};
  for (const motion of motions) {
    const delay = motion.delay ?? 0;
    const t = Math.max(0, Math.min(1, (p - delay) / (1 - delay)));
    const pulse = Math.sin(Math.PI * t);
    const [cx, cy] = motion.pivot ?? [12, 12];
    const transform = [];
    if (motion.move) transform.push(`translate(${motion.move[0] * pulse} ${motion.move[1] * pulse})`);
    if (motion.scale) {
      transform.push(
        `translate(${cx} ${cy}) scale(${Math.max(0.08, 1 + motion.scale[0] * pulse)} ${Math.max(
          0.08,
          1 + motion.scale[1] * pulse
        )}) translate(${-cx} ${-cy})`
      );
    }
    for (const part of motion.parts === 'glyph' ? ['glyph'] : motion.parts) {
      frame[part] = {
        ...(transform.length ? { transform: transform.join(' ') } : {}),
        ...(motion.trace ? { draw: Math.min(1, t * 1.8) } : {}),
      };
    }
  }
  return frame;
}

function createPainter(svg, frames) {
  const groups = new Map(
    Array.from(svg.querySelectorAll('[data-icon-part]')).map((g) => [g.dataset.iconPart, g])
  );
  const written = new Map();
  const lengths = new Map();
  const set = (node, name, value) => {
    let saved = written.get(node);
    if (!saved) written.set(node, (saved = new Map()));
    if (!saved.has(name)) saved.set(name, node.getAttribute(name));
    node.setAttribute(name, value);
  };
  return {
    paint(p) {
      for (const [part, f] of Object.entries(frames(p))) {
        const group = groups.get(part);
        if (!group) continue;
        if (f.transform) set(group, 'transform', f.transform);
        if (f.draw !== undefined) {
          for (const shape of group.querySelectorAll('path,rect,circle')) {
            const length = lengths.get(shape) ?? shape.getTotalLength();
            lengths.set(shape, length);
            set(shape, 'stroke-dasharray', `${length} ${length}`);
            set(shape, 'stroke-dashoffset', String(length * (1 - f.draw)));
          }
        }
      }
    },
    restore() {
      for (const [node, saved] of written) {
        for (const [name, before] of saved) {
          if (before === null) node.removeAttribute(name);
          else node.setAttribute(name, before);
        }
      }
      written.clear();
    },
  };
}

export function Icon({ name, size = 'default', className, ...props }) {
  return (
    <svg
      data-slot="icon"
      data-icon-name={name}
      data-icon-treatment="outline"
      viewBox="0 0 24 24"
      aria-hidden="true"
      className={cn(
        'v-icon [width:var(--icon-md)] [height:var(--icon-md)] [stroke:currentColor] [stroke-width:var(--icon-stroke)] [stroke-linecap:round] [stroke-linejoin:round] [fill:none] [flex:none]',
        size !== 'default' && `-${size}`,
        className
      )}
      {...props}
    >
      <g data-icon-ink="">
        <g data-icon-part="glyph">
          {(geometry[name] ?? []).map((part, i) => (
            <g key={i} data-icon-part={i}>
              {typeof part === 'string' ? <path d={part} /> : React.createElement(part[0], part[1])}
            </g>
          ))}
        </g>
      </g>
    </svg>
  );
}

const BUTTON_LIKE = 'button,a[href],[role=button],[role=switch],label';
const BLOCKED = ':disabled,[disabled],[aria-disabled="true"]';

export function AnimatedIcon({ name, preset = 'auto', active, size = 'default', className }) {
  const host = React.useRef(null);
  const { enabled, inView } = useMotionVisibility(host);
  const [hovered, setHovered] = React.useState(false);
  const [focused, setFocused] = React.useState(false);
  const [allowed, setAllowed] = React.useState(false);
  const [replay, setReplay] = React.useState(0);
  const [replaying, setReplaying] = React.useState(false);

  React.useEffect(() => {
    if (!replaying) return;
    const timer = setTimeout(() => setReplaying(false), 550);
    return () => clearTimeout(timer);
  }, [replay, replaying]);

  React.useEffect(() => {
    const node = host.current?.closest(BUTTON_LIKE) ?? host.current;
    if (!node) return;
    const eligible = () => !node.closest('[inert],[hidden]') && !node.matches(BLOCKED);
    const sync = () => {
      const ok = eligible();
      setAllowed(ok);
      if (!ok) {
        setHovered(false);
        setFocused(false);
        setReplaying(false);
      }
    };
    sync();
    const enter = (e) => {
      if (e.pointerType !== 'touch') setHovered(eligible());
    };
    const leave = () => setHovered(false);
    const focus = () => setFocused(eligible());
    const blur = (e) => {
      if (!node.contains(e.relatedTarget)) setFocused(false);
    };
    const press = (e) => {
      if (e instanceof KeyboardEvent && (e.repeat || (e.key !== 'Enter' && e.key !== ' '))) return;
      if (e instanceof PointerEvent && e.button !== 0) return;
      if (eligible()) {
        setReplay((v) => v + 1);
        setReplaying(true);
      }
    };
    node.addEventListener('pointerenter', enter);
    node.addEventListener('pointerleave', leave);
    node.addEventListener('focusin', focus);
    node.addEventListener('focusout', blur);
    node.addEventListener('pointerdown', press);
    node.addEventListener('keydown', press);
    const attributes = new MutationObserver(sync);
    for (let el = node; el; el = el.parentElement) {
      attributes.observe(el, {
        attributes: true,
        attributeFilter: ['disabled', 'aria-disabled', 'inert', 'hidden'],
      });
    }
    return () => {
      node.removeEventListener('pointerenter', enter);
      node.removeEventListener('pointerleave', leave);
      node.removeEventListener('focusin', focus);
      node.removeEventListener('focusout', blur);
      node.removeEventListener('pointerdown', press);
      node.removeEventListener('keydown', press);
      attributes.disconnect();
    };
  }, []);

  const running = allowed && enabled && inView && (active ?? (hovered || focused || replaying));
  const intent = preset === 'auto' ? 'semantic' : preset;

  React.useEffect(() => {
    const svg = host.current?.querySelector('[data-slot=icon]');
    const recipe = recipes[name];
    if (!running || !svg || (intent === 'semantic' && !recipe)) return;
    const frames = (p) => (intent === 'draw' ? { glyph: { draw: p } } : recipeFrame(recipe, p));
    const painter = createPainter(svg, frames);
    painter.paint(0);
    const controls = animate(0, 1, {
      duration: 0.55,
      ease: [0.22, 0.72, 0.22, 1],
      onUpdate: painter.paint,
      onComplete: painter.restore,
    });
    return () => {
      controls.stop();
      painter.restore();
    };
  }, [intent, running, name, active, replay]);

  return (
    <span
      ref={host}
      data-slot="animated-icon"
      data-preset={intent}
      data-animated={running || undefined}
      className="v-animated-icon"
    >
      <span>
        <Icon name={name} size={size} className={className} />
      </span>
    </span>
  );
}
