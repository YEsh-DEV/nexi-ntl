import React from 'react';
import { Membrane } from '../prompt-bond/Membrane';
import { cn, useMotionVisibility } from '../prompt-bond/controls';

/**
 * Calm, living WebGL organisms (pink #F0A4CC, blue #95BAE8, olive #A8BC75, yellow #F1D369).
 * Creatures drift organically around balanced home zones, lean subtly toward the cursor
 * only when it approaches them, and track the pointer smoothly with blinking eyes.
 */
const DEFAULT_CREATURES = [
  { tone: 0, radius: 44, x: 0.14, y: 0.30, lean: 24, drift: 26, speed: 0.65, phase: 0.2, eyes: true },
  { tone: 2, radius: 48, x: 0.86, y: 0.34, lean: 24, drift: 28, speed: 0.60, phase: 2.3, eyes: true },
  { tone: 0, radius: 30, x: 0.20, y: 0.74, lean: 20, drift: 22, speed: 0.78, phase: 4.0, eyes: true, smallEyes: true },
  { tone: 2, radius: 32, x: 0.80, y: 0.74, lean: 20, drift: 22, speed: 0.74, phase: 1.4, eyes: true, smallEyes: true },
  { tone: 0, radius: 20, x: 0.34, y: 0.20, lean: 16, drift: 24, speed: 0.90, phase: 3.5, eyes: false },
  { tone: 2, radius: 22, x: 0.66, y: 0.80, lean: 16, drift: 24, speed: 0.86, phase: 5.1, eyes: false },
];

export function CursorOrganisms({
  creatures = DEFAULT_CREATURES,
  blend = 44,
  wobble = 1.35,
  contour = 0,
  followStrength = 1,
  className,
  style,
}) {
  const hostRef = React.useRef(null);
  const membraneRef = React.useRef(null);
  const eyeRefs = React.useRef([]);
  const pointerClientRef = React.useRef({ clientX: 0, clientY: 0, seen: false, pulse: 0 });
  const sizeRef = React.useRef({ width: 0, height: 0 });
  const bodiesRef = React.useRef(null);
  const { enabled, inView } = useMotionVisibility(hostRef);

  const ensureBodies = React.useCallback(
    (width, height) => {
      const k = Math.max(0.66, Math.min(1.2, width / 1140));
      if (!bodiesRef.current || bodiesRef.current.length !== creatures.length) {
        bodiesRef.current = creatures.map((c) => ({
          x: c.x * width,
          y: c.y * height,
          prevX: c.x * width,
          prevY: c.y * height,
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

  React.useEffect(() => {
    const onMove = (e) => {
      pointerClientRef.current.clientX = e.clientX;
      pointerClientRef.current.clientY = e.clientY;
      pointerClientRef.current.seen = true;
    };
    const onDown = (e) => {
      pointerClientRef.current.clientX = e.clientX;
      pointerClientRef.current.clientY = e.clientY;
      pointerClientRef.current.seen = true;
      pointerClientRef.current.pulse = 1;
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
      const host = hostRef.current;
      if (width > 10 && height > 10 && m && host) {
        ensureBodies(width, height);
        const bodies = bodiesRef.current;
        const pc = pointerClientRef.current;
        const rect = host.getBoundingClientRect();
        const active = enabled && inView;
        if (active) elapsed += dt;
        pc.pulse = Math.max(0, pc.pulse - dt * 2.5);

        const px = pc.clientX - rect.left;
        const py = pc.clientY - rect.top;
        const pointerInside = pc.seen && px >= -120 && px <= width + 120 && py >= -120 && py <= height + 120;

        const cells = [];
        for (let i = 0; i < bodies.length; i++) {
          const b = bodies[i];
          const sp = b.spec;
          const homeX = sp.x * width;
          const homeY = sp.y * height;

          // Calm, fluid figure-8 wander around each creature's home anchor
          const driftAmp = sp.drift ?? 24;
          const spd = sp.speed ?? 0.7;
          const driftX =
            Math.cos(elapsed * 0.58 * spd + sp.phase) * driftAmp +
            Math.sin(elapsed * 0.31 * spd + sp.phase * 1.7) * (driftAmp * 0.45);
          const driftY =
            Math.sin(elapsed * 0.52 * spd + sp.phase * 1.2) * (driftAmp * 0.85) +
            Math.cos(elapsed * 0.27 * spd + sp.phase) * (driftAmp * 0.35);

          let targetX = homeX + driftX;
          let targetY = homeY + driftY;

          // Polite local lean: gently inclines toward the pointer when it passes within ~240px
          if (pointerInside && active) {
            const dx = px - targetX;
            const dy = py - targetY;
            const dist = Math.hypot(dx, dy) || 1;
            const radius = 240;
            if (dist < radius) {
              const t = 1 - dist / radius;
              const smooth = t * t * (3 - 2 * t);
              const maxLean = (sp.lean ?? 22) * followStrength;
              targetX += (dx / dist) * smooth * maxLean;
              targetY += (dy / dist) * smooth * maxLean;
            }

            if (pc.pulse > 0.04 && dist < 210) {
              const kick = ((210 - dist) / 210) * 26 * pc.pulse;
              targetX -= (dx / dist) * kick;
              targetY -= (dy / dist) * kick;
            }
          }

          const margin = b.r + 12;
          targetX = Math.min(width - margin, Math.max(margin, targetX));
          targetY = Math.min(height - margin, Math.max(margin, targetY));

          if (active) {
            // Silky exponential lerp — zero jitter or overshoot
            const ease = 1 - Math.exp(-3.4 * dt);
            b.prevX = b.x;
            b.prevY = b.y;
            b.x += (targetX - b.x) * ease;
            b.y += (targetY - b.y) * ease;
            b.vx = (b.x - b.prevX) / dt;
            b.vy = (b.y - b.prevY) / dt;
          } else {
            b.x = homeX;
            b.y = homeY;
            b.vx = 0;
            b.vy = 0;
          }

          const speed = Math.hypot(b.vx, b.vy);
          const stretch = Math.min(0.18, speed / 340);
          const rot = speed > 6 ? Math.atan2(b.vy, b.vx) : 0;
          const breath = 1 + 0.04 * Math.sin(elapsed * 1.7 + sp.phase);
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
            const lookTargetX = pointerInside ? px : width * 0.5;
            const lookTargetY = pointerInside ? py : height * 0.45;
            const lx = lookTargetX - b.x;
            const ly = lookTargetY - b.y;
            const ld = Math.hypot(lx, ly) || 1;
            const gaze = Math.min(1, ld / 170) * 5.2;
            const ex = b.x + (lx / ld) * gaze;
            const ey = b.y + (ly / ld) * gaze - 1.5;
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
