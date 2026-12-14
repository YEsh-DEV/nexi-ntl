import React from 'react';
import { Membrane } from '../prompt-bond/Membrane';
import { cn, useMotionVisibility } from '../prompt-bond/controls';

/**
 * Interactive liquid WebGL organisms (pink #F0A4CC, blue #95BAE8, olive #A8BC75, yellow #F1D369)
 * with cursor-following magnetic attraction, velocity stretch, smooth metaball merging, and
 * pointer-tracking blinking eyes.
 */
const DEFAULT_CREATURES = [
  // Primary pink & blue lead creatures
  { tone: 0, radius: 44, x: 0.14, y: 0.30, follow: 0.58, orbit: 72, speed: 1.0, phase: 0.2, eyes: true },
  { tone: 2, radius: 48, x: 0.86, y: 0.34, follow: 0.54, orbit: 82, speed: 0.92, phase: 2.1, eyes: true },
  { tone: 0, radius: 32, x: 0.24, y: 0.76, follow: 0.72, orbit: 60, speed: 1.15, phase: 4.0, eyes: true, smallEyes: true },
  { tone: 2, radius: 34, x: 0.78, y: 0.74, follow: 0.68, orbit: 64, speed: 1.1, phase: 1.4, eyes: true, smallEyes: true },
  // Soft accent droplets that bridge into the primary creatures
  { tone: 0, radius: 22, x: 0.42, y: 0.18, follow: 0.85, orbit: 46, speed: 1.32, phase: 3.3, eyes: false },
  { tone: 2, radius: 24, x: 0.62, y: 0.82, follow: 0.82, orbit: 50, speed: 1.25, phase: 5.1, eyes: false },
  { tone: 1, radius: 19, x: 0.08, y: 0.62, follow: 0.35, orbit: 90, speed: 0.8, phase: 0.9, eyes: false },
  { tone: 3, radius: 18, x: 0.91, y: 0.64, follow: 0.35, orbit: 95, speed: 0.85, phase: 2.7, eyes: false },
];

export function CursorOrganisms({
  creatures = DEFAULT_CREATURES,
  blend = 46,
  wobble = 1.4,
  contour = 0.55,
  followStrength = 1,
  className,
  style,
}) {
  const hostRef = React.useRef(null);
  const membraneRef = React.useRef(null);
  const eyeRefs = React.useRef([]);
  const pointerRef = React.useRef({ x: 0, y: 0, active: false, pulse: 0 });
  const sizeRef = React.useRef({ width: 0, height: 0 });
  const bodiesRef = React.useRef(null);
  const { enabled, inView } = useMotionVisibility(hostRef);

  const ensureBodies = React.useCallback(
    (width, height) => {
      const k = Math.max(0.65, Math.min(1.25, width / 1100));
      if (!bodiesRef.current || bodiesRef.current.length !== creatures.length) {
        bodiesRef.current = creatures.map((c) => ({
          x: c.x * width,
          y: c.y * height,
          vx: 0,
          vy: 0,
          r: c.radius * k,
          spec: c,
        }));
      } else {
        bodiesRef.current.forEach((b, idx) => {
          b.r = creatures[idx].radius * k;
          b.spec = creatures[idx];
        });
      }
    },
    [creatures]
  );

  const onMeasure = React.useCallback(
    ({ width, height }) => {
      sizeRef.current = { width, height };
      ensureBodies(width, height);
    },
    [ensureBodies]
  );

  // Track pointer globally across window so organisms react smoothly even over interactive buttons/cards
  React.useEffect(() => {
    const onMove = (e) => {
      const el = hostRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const inside =
        e.clientX >= rect.left - 120 &&
        e.clientX <= rect.right + 120 &&
        e.clientY >= rect.top - 120 &&
        e.clientY <= rect.bottom + 120;
      pointerRef.current.x = e.clientX - rect.left;
      pointerRef.current.y = e.clientY - rect.top;
      pointerRef.current.active = inside;
    };
    const onDown = () => {
      if (pointerRef.current.active) {
        pointerRef.current.pulse = 1;
      }
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerdown', onDown, { passive: true });
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerdown', onDown);
    };
  }, []);

  React.useEffect(() => {
    let raf = 0;
    let last = performance.now();
    let elapsed = 0;

    const tick = (now) => {
      const dt = Math.min(0.04, Math.max(0.001, (now - last) / 1000));
      last = now;

      const { width, height } = sizeRef.current;
      const m = membraneRef.current;
      if (width > 10 && height > 10 && m) {
        ensureBodies(width, height);
        const bodies = bodiesRef.current;
        const p = pointerRef.current;
        const active = enabled && inView;
        if (active) elapsed += dt;
        p.pulse = Math.max(0, p.pulse - dt * 2.8);

        const cells = [];
        for (let i = 0; i < bodies.length; i++) {
          const b = bodies[i];
          const sp = b.spec;
          const homeX = sp.x * width;
          const homeY = sp.y * height;
          const driftX = Math.cos(elapsed * 0.45 * sp.speed + sp.phase) * 28;
          const driftY = Math.sin(elapsed * 0.52 * sp.speed + sp.phase * 1.3) * 22;

          let targetX = homeX + driftX;
          let targetY = homeY + driftY;

          if (p.active && active) {
            const dx = p.x - homeX;
            const dy = p.y - homeY;
            const dist = Math.hypot(dx, dy) || 1;
            const reach = Math.max(width, height) * 0.55;
            const factor = Math.max(0, 1 - dist / reach) * sp.follow * followStrength;
            // Smooth orbit offset around cursor so creatures swarm playfully instead of colliding on 1px
            const angle = elapsed * 0.9 * sp.speed + sp.phase;
            const offsetX = Math.cos(angle) * sp.orbit;
            const offsetY = Math.sin(angle) * sp.orbit;
            targetX = homeX + driftX + (p.x + offsetX - homeX) * factor;
            targetY = homeY + driftY + (p.y + offsetY - homeY) * factor;

            if (p.pulse > 0.05) {
              const pdx = b.x - p.x;
              const pdy = b.y - p.y;
              const pd = Math.hypot(pdx, pdy) || 1;
              if (pd < 240) {
                const kick = ((240 - pd) / 240) * 140 * p.pulse;
                targetX += (pdx / pd) * kick;
                targetY += (pdy / pd) * kick;
              }
            }
          }

          // Clamp away from hard container edges so strokes & contour lines remain crisp
          const margin = b.r + 14;
          targetX = Math.min(width - margin, Math.max(margin, targetX));
          targetY = Math.min(height - margin, Math.max(margin, targetY));

          if (active) {
            const spring = 5.2 * dt;
            const damping = Math.exp(-3.6 * dt);
            b.vx = (b.vx + (targetX - b.x) * spring * 12) * damping;
            b.vy = (b.vy + (targetY - b.y) * spring * 12) * damping;
            b.x += b.vx * dt;
            b.y += b.vy * dt;
          } else {
            b.x = homeX;
            b.y = homeY;
          }

          // Soft inter-organism spacing so eyes don't stack on top of each other
          for (let j = i + 1; j < bodies.length; j++) {
            const other = bodies[j];
            const ox = b.x - other.x;
            const oy = b.y - other.y;
            const d = Math.hypot(ox, oy) || 1;
            const minD = (b.r + other.r) * 0.92;
            if (d < minD) {
              const push = ((minD - d) / minD) * 0.45;
              b.x += (ox / d) * push * 18;
              b.y += (oy / d) * push * 18;
              other.x -= (ox / d) * push * 18;
              other.y -= (oy / d) * push * 18;
            }
          }

          const speed = Math.hypot(b.vx, b.vy);
          const stretch = Math.min(0.28, speed / 260);
          const rot = speed > 4 ? Math.atan2(b.vy, b.vx) : 0;
          const breath = 1 + 0.04 * Math.sin(elapsed * 1.8 + sp.phase);
          const rx = b.r * (1 + stretch) * breath;
          const ry = b.r * (1 - stretch * 0.45) * breath;

          cells.push({
            x: b.x,
            y: b.y,
            hw: rx,
            hh: ry,
            r: b.r * breath,
            tone: sp.tone,
            rot,
            w: 1,
          });

          const eyeEl = eyeRefs.current[i];
          if (eyeEl && sp.eyes) {
            const lookTargetX = p.active ? p.x : width * 0.5;
            const lookTargetY = p.active ? p.y : height * 0.5;
            const lx = lookTargetX - b.x;
            const ly = lookTargetY - b.y;
            const ld = Math.hypot(lx, ly) || 1;
            const gaze = Math.min(1, ld / 160) * 5.5;
            const ex = b.x + (lx / ld) * gaze;
            const ey = b.y + (ly / ld) * gaze - 2;
            eyeEl.style.transform = `translate3d(${ex.toFixed(1)}px, ${ey.toFixed(1)}px, 0)`;
            eyeEl.style.opacity = '1';
          }
        }

        m.draw({
          cells,
          strands: [],
          blend,
          wobble: enabled ? wobble : 0,
          contour,
          time: elapsed,
        });
      }

      if (enabled && inView) {
        raf = requestAnimationFrame(tick);
      }
    };

    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [creatures, blend, wobble, contour, followStrength, enabled, inView, ensureBodies]);

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      className={cn('pointer-events-none absolute inset-0 overflow-hidden', className)}
      style={style}
    >
      <Membrane
        ref={membraneRef}
        onMeasure={onMeasure}
        className="w-full h-full"
        style={{ position: 'absolute', inset: 0 }}
      />
      {creatures.map(
        (c, i) =>
          c.eyes && (
            <span
              key={i}
              ref={(el) => {
                eyeRefs.current[i] = el;
              }}
              className="org-eyes"
              data-small={c.smallEyes ? 'true' : undefined}
              style={{ opacity: 0 }}
            >
              <i style={{ animationDelay: `${-(i * 1.4)}s` }} />
              <i style={{ animationDelay: `${-(i * 1.4)}s` }} />
            </span>
          )
      )}
    </div>
  );
}
