import React, { useCallback, useEffect, useRef } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { Membrane } from '../prompt-bond/Membrane';

gsap.registerPlugin(ScrollTrigger);

/**
 * 3 Pink (#F0A4CC, tone: 0) + 3 Blue (#95BAE8, tone: 2) organisms.
 * In Hero, all 6 gather cleanly on the right-hand aquatic stage opposite the left copy.
 * As the user scrolls down, Pink fans calmly down the left lane and Blue down the right lane
 * through [Hero -> About -> Sandbox -> Reviews -> Footer] without overlapping card copy.
 */
const ORGANISM_SPECS = [
  {
    id: 'pink-lead',
    tone: 0,
    radius: 44,
    drift: 18,
    lean: 18,
    speed: 0.64,
    phase: 0.2,
    eyes: true,
    waypoints: [
      { x: 0.67, y: 0.35, s: 1.04 }, // Hero right-half top-left
      { x: 0.04, y: 0.54, s: 0.92 }, // About left flank
      { x: 0.04, y: 0.31, s: 0.88 }, // Sandbox left rail
      { x: 0.05, y: 0.42, s: 0.92 }, // Reviews left flank
      { x: 0.12, y: 0.40, s: 0.96 }, // Footer left
    ],
  },
  {
    id: 'blue-lead',
    tone: 2,
    radius: 48,
    drift: 20,
    lean: 18,
    speed: 0.60,
    phase: 2.3,
    eyes: true,
    waypoints: [
      { x: 0.85, y: 0.44, s: 1.04 }, // Hero right-half outer-right
      { x: 0.88, y: 0.24, s: 0.94 }, // About open top-right header
      { x: 0.96, y: 0.32, s: 0.88 }, // Sandbox right rail
      { x: 0.88, y: 0.25, s: 0.94 }, // Reviews open top-right header
      { x: 0.88, y: 0.42, s: 0.96 }, // Footer right
    ],
  },
  {
    id: 'pink-mid',
    tone: 0,
    radius: 29,
    drift: 15,
    lean: 16,
    speed: 0.78,
    phase: 4.1,
    eyes: true,
    smallEyes: true,
    waypoints: [
      { x: 0.78, y: 0.68, s: 1.0 },  // Hero right-half lower-right
      { x: 0.055, y: 0.72, s: 0.94 }, // About lower-left flank
      { x: 0.045, y: 0.75, s: 0.90 }, // Sandbox lower-left rail
      { x: 0.06, y: 0.76, s: 0.94 }, // Reviews lower-left marquee
      { x: 0.20, y: 0.77, s: 0.96 }, // Footer lower-left
    ],
  },
  {
    id: 'blue-mid',
    tone: 2,
    radius: 31,
    drift: 15,
    lean: 16,
    speed: 0.74,
    phase: 1.4,
    eyes: true,
    smallEyes: true,
    waypoints: [
      { x: 0.62, y: 0.62, s: 1.0 },  // Hero right-half lower-left
      { x: 0.95, y: 0.66, s: 0.94 }, // About right flank
      { x: 0.955, y: 0.74, s: 0.90 }, // Sandbox lower-right rail
      { x: 0.94, y: 0.76, s: 0.94 }, // Reviews lower-right marquee
      { x: 0.80, y: 0.78, s: 0.96 }, // Footer lower-right
    ],
  },
  {
    id: 'pink-drop',
    tone: 0,
    radius: 19,
    drift: 13,
    lean: 14,
    speed: 0.88,
    phase: 3.4,
    eyes: false,
    waypoints: [
      { x: 0.88, y: 0.26, s: 1.0 },  // Hero right-half upper accent
      { x: 0.085, y: 0.86, s: 0.94 }, // About bottom-left breathing pocket
      { x: 0.035, y: 0.53, s: 0.90 }, // Sandbox mid-left rail
      { x: 0.04, y: 0.24, s: 0.94 }, // Reviews upper-left flank
      { x: 0.07, y: 0.62, s: 0.96 }, // Footer far-left
    ],
  },
  {
    id: 'blue-drop',
    tone: 2,
    radius: 21,
    drift: 13,
    lean: 14,
    speed: 0.84,
    phase: 5.1,
    eyes: false,
    waypoints: [
      { x: 0.89, y: 0.77, s: 1.0 },  // Hero right-half bottom accent
      { x: 0.77, y: 0.17, s: 0.94 }, // About open top-right accent
      { x: 0.965, y: 0.53, s: 0.90 }, // Sandbox mid-right rail
      { x: 0.77, y: 0.18, s: 0.94 }, // Reviews open top-right accent
      { x: 0.93, y: 0.63, s: 0.96 }, // Footer far-right
    ],
  },
];

function smoothstep(t) {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

function measureSectionStops() {
  const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  const vh = window.innerHeight || 900;
  const scrollY = window.scrollY;

  const stopFor = (el, vhOffsetFrac, fallback) => {
    if (!el) return fallback;
    const absTop = el.getBoundingClientRect().top + scrollY;
    return Math.max(0.05, Math.min(0.95, (absTop - vh * vhOffsetFrac) / maxScroll));
  };

  const p0 = 0;
  const p1 = stopFor(document.getElementById('about'), 0.14, 0.24);
  const p2 = Math.max(p1 + 0.08, stopFor(document.getElementById('sandbox'), 0.08, 0.52));
  const p3 = Math.max(p2 + 0.08, stopFor(document.getElementById('reviews'), 0.10, 0.78));
  const p4 = 1;
  return [p0, Math.min(p1, 0.84), Math.min(p2, 0.9), Math.min(p3, 0.96), p4];
}

export function ScrollOrganisms({
  blend = 44,
  wobble = 1.25,
  contour = 0,
  followStrength = 0.92,
}) {
  const hostRef = useRef(null);
  const membraneRef = useRef(null);
  const eyeRefs = useRef([]);
  const sizeRef = useRef({ width: 0, height: 0 });
  const pointerRef = useRef({ clientX: 0, clientY: 0, seen: false, pulse: 0 });
  const stopsRef = useRef([0, 0.24, 0.52, 0.78, 1]);
  const scrollStateRef = useRef({ prevY: 0, velocityY: 0, lagY: 0, smoothProg: 0 });
  const bodiesRef = useRef(null);

  const ensureBodies = useCallback((width, height) => {
    const k = width < 640 ? 0.52 : width < 1024 ? 0.72 : Math.max(0.76, Math.min(1.16, width / 1180));
    if (!bodiesRef.current || bodiesRef.current.length !== ORGANISM_SPECS.length) {
      bodiesRef.current = ORGANISM_SPECS.map((sp) => ({
        x: sp.waypoints[0].x * width,
        y: sp.waypoints[0].y * height,
        prevX: sp.waypoints[0].x * width,
        prevY: sp.waypoints[0].y * height,
        vx: 0,
        vy: 0,
        r: sp.radius * k * sp.waypoints[0].s,
        spec: sp,
      }));
    }
  }, []);

  const onMeasure = useCallback(
    ({ width, height }) => {
      sizeRef.current = { width, height };
      ensureBodies(width, height);
    },
    [ensureBodies]
  );

  useEffect(() => {
    const recalibrate = () => {
      stopsRef.current = measureSectionStops();
    };
    recalibrate();
    ScrollTrigger.addEventListener('refresh', recalibrate);

    const bodyObs = new ResizeObserver(recalibrate);
    bodyObs.observe(document.body);
    window.addEventListener('resize', recalibrate, { passive: true });
    const t = window.setTimeout(recalibrate, 350);

    return () => {
      window.clearTimeout(t);
      ScrollTrigger.removeEventListener('refresh', recalibrate);
      bodyObs.disconnect();
      window.removeEventListener('resize', recalibrate);
    };
  }, []);

  useEffect(() => {
    const onMove = (e) => {
      pointerRef.current.clientX = e.clientX;
      pointerRef.current.clientY = e.clientY;
      pointerRef.current.seen = true;
    };
    const onDown = (e) => {
      pointerRef.current.clientX = e.clientX;
      pointerRef.current.clientY = e.clientY;
      pointerRef.current.seen = true;
      pointerRef.current.pulse = 1;
    };
    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerdown', onDown, { passive: true });
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerdown', onDown);
    };
  }, []);

  useEffect(() => {
    let raf = 0;
    let last = performance.now();
    let elapsed = 0;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    scrollStateRef.current.prevY = window.scrollY;

    const tick = (now) => {
      const dt = Math.min(0.04, Math.max(0.001, (now - last) / 1000));
      last = now;

      const isActive = !reduced.matches && !document.hidden;
      if (isActive) elapsed += dt;

      const curY = window.scrollY;
      const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      const rawProg = Math.max(0, Math.min(1, curY / maxScroll));

      const st = scrollStateRef.current;
      const dyScroll = curY - st.prevY;
      st.prevY = curY;

      if (isActive) {
        st.smoothProg += (rawProg - st.smoothProg) * Math.min(1, dt * 8.5);
        const instantVel = dyScroll / dt;
        st.velocityY += (instantVel - st.velocityY) * Math.min(1, dt * 8);
        const targetLag = Math.max(-34, Math.min(34, -st.velocityY * 0.026));
        st.lagY += (targetLag - st.lagY) * Math.min(1, dt * 6.5);
      } else {
        st.smoothProg = rawProg;
        st.lagY = 0;
      }

      const stops = stopsRef.current;
      const p = st.smoothProg;
      let seg = 0;
      while (seg < stops.length - 2 && p > stops[seg + 1]) seg++;
      const span = Math.max(0.001, stops[seg + 1] - stops[seg]);
      const localT = smoothstep((p - stops[seg]) / span);

      const { width, height } = sizeRef.current;
      const m = membraneRef.current;
      if (width > 10 && height > 10 && m) {
        ensureBodies(width, height);
        const k =
          width < 640 ? 0.52 : width < 1024 ? 0.72 : Math.max(0.76, Math.min(1.16, width / 1180));
        const bodies = bodiesRef.current;
        const pc = pointerRef.current;
        pc.pulse = Math.max(0, pc.pulse - dt * 2.5);

        const px = pc.clientX;
        const py = pc.clientY;
        const pointerInside =
          pc.seen && px >= -100 && px <= width + 100 && py >= -100 && py <= height + 100;

        const mobileScale = width < 768 ? 0.55 : width < 1024 ? 0.78 : 1;
        const cells = [];

        for (let i = 0; i < bodies.length; i++) {
          const b = bodies[i];
          const sp = b.spec;
          const a = sp.waypoints[seg];
          const next = sp.waypoints[seg + 1] ?? a;

          let xFrac = a.x + (next.x - a.x) * localT;
          let yFrac = a.y + (next.y - a.y) * localT;
          const sFrac = a.s + (next.s - a.s) * localT;

          // Keep mobile/tablet Hero below copy & middle sections tucked cleanly along edges
          if (width < 1024) {
            if (seg === 0) {
              const mobileHeroY = 0.72 + (i % 3) * 0.08 * (1 - localT);
              yFrac = yFrac + (mobileHeroY - yFrac) * (1 - localT);
            }
            if (seg > 0 && seg < 4) {
              xFrac = xFrac < 0.5 ? Math.min(0.08, xFrac) : Math.max(0.92, xFrac);
            }
          }

          b.r = sp.radius * k * sFrac;

          const homeX = xFrac * width;
          const homeY = yFrac * height + st.lagY * (0.6 + (i % 3) * 0.2) * mobileScale;

          const driftAmp = (sp.drift ?? 18) * mobileScale;
          const spd = sp.speed ?? 0.7;
          const driftX =
            Math.cos(elapsed * 0.56 * spd + sp.phase) * driftAmp +
            Math.sin(elapsed * 0.29 * spd + sp.phase * 1.7) * (driftAmp * 0.42);
          const driftY =
            Math.sin(elapsed * 0.50 * spd + sp.phase * 1.2) * (driftAmp * 0.85) +
            Math.cos(elapsed * 0.26 * spd + sp.phase) * (driftAmp * 0.35);

          let targetX = homeX + driftX;
          let targetY = homeY + driftY;

          if (pointerInside && isActive) {
            const dx = px - targetX;
            const dy = py - targetY;
            const dist = Math.hypot(dx, dy) || 1;
            const radius = 210;
            if (dist < radius) {
              const t = 1 - dist / radius;
              const smooth = t * t * (3 - 2 * t);
              const maxLean = (sp.lean ?? 16) * followStrength * mobileScale;
              targetX += (dx / dist) * smooth * maxLean;
              targetY += (dy / dist) * smooth * maxLean;
            }
            if (pc.pulse > 0.04 && dist < 210) {
              const kick = ((210 - dist) / 210) * 22 * pc.pulse;
              targetX -= (dx / dist) * kick;
              targetY -= (dy / dist) * kick;
            }
          }

          const margin = b.r + 8;
          targetX = Math.min(width - margin, Math.max(margin, targetX));
          targetY = Math.min(height - margin, Math.max(margin, targetY));

          if (isActive) {
            const ease = 1 - Math.exp(-5.4 * dt);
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
          const stretch = Math.min(0.18, speed / 380);
          const rot = speed > 6 ? Math.atan2(b.vy, b.vx) : 0;
          const breath = 1 + 0.04 * Math.sin(elapsed * 1.65 + sp.phase);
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
            const gaze = Math.min(1, ld / 170) * 5.0;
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
          wobble: isActive ? wobble : 0,
          contour,
          time: elapsed,
        });
      }

      if (isActive) {
        raf = requestAnimationFrame(tick);
      }
    };

    raf = requestAnimationFrame(tick);
    const onVis = () => {
      if (!document.hidden && !raf) {
        last = performance.now();
        raf = requestAnimationFrame(tick);
      }
    };
    document.addEventListener('visibilitychange', onVis);
    return () => {
      cancelAnimationFrame(raf);
      document.removeEventListener('visibilitychange', onVis);
    };
  }, [blend, wobble, contour, followStrength, ensureBodies]);

  return (
    <div
      ref={hostRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-[6] overflow-hidden opacity-45 md:opacity-100"
    >
      <Membrane
        ref={membraneRef}
        onMeasure={onMeasure}
        className="w-full h-full"
        style={{ position: 'absolute', inset: 0 }}
      />
      {ORGANISM_SPECS.map(
        (c, i) =>
          c.eyes && (
            <span
              key={c.id}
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

export default ScrollOrganisms;
