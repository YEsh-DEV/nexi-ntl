import React from 'react';
import { clsx } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { motion } from 'motion/react';

export function cn(...inputs) {
  return twMerge(clsx(inputs));
}

export function subscribePreferences(listener) {
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  media.addEventListener('change', listener);
  document.addEventListener('visibilitychange', listener);
  return () => {
    media.removeEventListener('change', listener);
    document.removeEventListener('visibilitychange', listener);
  };
}

export const readPreferences = () =>
  document.visibilityState === 'visible' && !window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Stillness gate: motion is enabled in a visible tab without reduced-motion and while visible in viewport. */
export function useMotionVisibility(ref, mountedElement) {
  const enabled = React.useSyncExternalStore(subscribePreferences, readPreferences, () => false);
  const [inView, setInView] = React.useState(false);

  React.useEffect(() => {
    const element = mountedElement ?? ref.current;
    if (!element) {
      setInView(false);
      return;
    }
    const observer = new IntersectionObserver(([entry]) => setInView(entry.isIntersecting), {
      threshold: 0.1,
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref, mountedElement]);

  return { enabled, inView };
}

const BUTTON =
  'v-btn [display:inline-flex] items-center justify-center gap-[var(--s-2)] rounded-[var(--r-pill)] font-[number:var(--fw-control)] whitespace-nowrap motion-safe:active:[transform:translateY(1px)] -ghost bg-transparent text-[color:var(--v-text)] hover:bg-[var(--v-beige)] py-0';
const SIZE = {
  default: 'h-[var(--ctl-md)] px-[var(--s-5)] text-[length:var(--fs-control)]',
  sm: '-sm h-[var(--ctl-sm)] px-[var(--s-4)] text-[length:var(--fs-small)]',
};

export function Button({ size = 'default', className, disabled, type = 'button', onClick, ...props }) {
  return (
    <button
      data-slot="button"
      data-part="root"
      data-state={disabled ? 'disabled' : 'rest'}
      type={type}
      disabled={disabled}
      aria-disabled={disabled || undefined}
      onClick={(event) => {
        if (disabled) {
          event.preventDefault();
          return;
        }
        onClick?.(event);
      }}
      className={cn(BUTTON, SIZE[size], 'leading-none', className)}
      {...props}
    />
  );
}

export function InputControl({ className, ...props }) {
  return (
    <input
      data-slot="input-control"
      data-part="input"
      className={cn(
        'min-w-0 flex-1 h-full [border:0] bg-transparent [outline:0] [padding:1px_2px] placeholder:text-[color:var(--v-text-2)]',
        className
      )}
      {...props}
    />
  );
}

export function BubbleMe({ className, ...props }) {
  return (
    <div
      data-slot="bubble-content"
      data-part="content"
      className={cn(
        'v-bubble [display:inline-block] [max-width:min(80%,52ch)] [padding:var(--s-3)_var(--s-4)_var(--s-3)] [font-size:var(--fs-control)] [line-height:1.4] [overflow-wrap:anywhere] [position:relative] -me',
        className
      )}
      {...props}
    />
  );
}

let previousZone = -1;
let pendingOrigin;

function variedThemeOrigin(width, height, prev = -1) {
  const zones = [
    [0.07, 0.07],
    [0.93, 0.07],
    [0.93, 0.93],
    [0.07, 0.93],
    [0.94, 0.5],
    [0.5, 0.06],
  ];
  let zone = Math.floor(Math.random() * (prev >= 0 ? zones.length - 1 : zones.length));
  if (prev >= 0 && zone >= prev) zone++;
  const [x, y] = zones[zone];
  return {
    origin: {
      x: Math.max(12, Math.min(width - 12, width * x)),
      y: Math.max(12, Math.min(height - 12, height * y)),
    },
    zone,
  };
}

function themeRevealPath(progress, origin, width, height, phase = 0) {
  const p = Math.max(0, Math.min(1, progress));
  const w = Math.max(1, width);
  const h = Math.max(1, height);
  const x = Math.max(0, Math.min(w, origin.x));
  const y = Math.max(0, Math.min(h, origin.y));
  const reach = Math.hypot(Math.max(x, w - x), Math.max(y, h - y)) / 0.72;
  const pts = Array.from({ length: 12 }, (_, idx) => {
    const angle = (idx * Math.PI) / 6;
    const radius =
      reach *
      p *
      (1 + 0.12 * Math.sin(angle * 3 + p * 0.65 + phase) + 0.065 * Math.cos(angle * 5 - p * 0.35 - phase * 0.7));
    return { x: x + Math.cos(angle) * radius, y: y + Math.sin(angle) * radius };
  });
  const f = (n) => Number(n.toFixed(1));
  let path = `M${f(pts[0].x)} ${f(pts[0].y)}`;
  for (let i = 0; i < pts.length; i++) {
    const b = pts[(i + 11) % 12];
    const s = pts[i];
    const e = pts[(i + 1) % 12];
    const a = pts[(i + 2) % 12];
    path += `C${f(s.x + (e.x - b.x) / 6)} ${f(s.y + (e.y - b.y) / 6)} ${f(e.x - (a.x - s.x) / 6)} ${f(e.y - (a.y - s.y) / 6)} ${f(e.x)} ${f(e.y)}`;
  }
  return `${path}Z`;
}

export function setThemeOriginFromElement(el) {
  if (!el || typeof el.getBoundingClientRect !== 'function') return;
  const r = el.getBoundingClientRect();
  pendingOrigin = {
    origin: { x: r.left + r.width / 2, y: r.top + r.height / 2 },
    time: performance.now(),
  };
}

let activeThemeCleanup = null;

export function applyTheme(mode, quiet = false) {
  const root = document.documentElement;
  if (root.dataset.mode === mode && !activeThemeCleanup) return;

  // Finish any in-flight ViewTransition immediately so rapid toggling never gets stuck
  if (activeThemeCleanup) {
    activeThemeCleanup();
    activeThemeCleanup = null;
  }

  const set = () => {
    root.dataset.mode = mode;
    root.classList.toggle('dark', mode === 'dark');
  };
  const still = quiet || document.hidden || matchMedia('(prefers-reduced-motion: reduce)').matches;
  const activation =
    pendingOrigin && performance.now() - pendingOrigin.time < 1500 ? pendingOrigin.origin : undefined;
  pendingOrigin = undefined;

  if (
    still ||
    typeof document.startViewTransition !== 'function' ||
    !CSS.supports('clip-path', 'path("M0 0L1 0L1 1Z")')
  ) {
    set();
    return;
  }

  const w = root.clientWidth;
  const h = root.clientHeight;
  const choice = variedThemeOrigin(w, h, previousZone);
  if (!activation) previousZone = choice.zone;
  const origin = activation ?? choice.origin;
  const phase = Math.random() * Math.PI * 2;
  root.setAttribute('data-theme-reveal', mode);
  root.style.setProperty('--v-theme-clip', `path("${themeRevealPath(0, origin, w, h, phase)}")`);

  let rafId = 0;
  let cleaned = false;
  let view = null;

  const cleanup = () => {
    if (cleaned) return;
    cleaned = true;
    if (rafId) cancelAnimationFrame(rafId);
    try {
      view?.skipTransition?.();
    } catch {
      // Ignore already-finished transition errors
    }
    root.removeAttribute('data-theme-reveal');
    root.style.removeProperty('--v-theme-clip');
    if (activeThemeCleanup === cleanup) {
      activeThemeCleanup = null;
    }
  };
  activeThemeCleanup = cleanup;

  try {
    view = document.startViewTransition(set);
    view.ready
      .then(() => {
        if (cleaned) return;
        const start = performance.now();
        const dur = 620;
        const step = (now) => {
          if (cleaned) return;
          const t = Math.min(1, (now - start) / dur);
          const eased = 1 - Math.pow(1 - t, 3);
          root.style.setProperty('--v-theme-clip', `path("${themeRevealPath(eased, origin, w, h, phase)}")`);
          if (t < 1) {
            rafId = requestAnimationFrame(step);
          } else {
            cleanup();
          }
        };
        rafId = requestAnimationFrame(step);
      })
      .catch(cleanup);
    view.finished.then(cleanup, cleanup);
  } catch {
    cleanup();
    set();
  }
}

const SUN =
  'M12 5C15.866 5 19 8.134 19 12C19 15.866 15.866 19 12 19C8.134 19 5 15.866 5 12C5 8.134 8.134 5 12 5Z';
const MOON =
  'M18.9 15.2C17.2 19.3 12.9 21.2 8.8 19.4C4.7 17.6 2.7 13 4.4 8.8C5.4 6.2 7.7 4.3 10.4 3.8C8.1 10.4 12.3 16.8 18.9 15.2Z';
const SPRING = { type: 'spring', stiffness: 360, damping: 32, mass: 0.85 };

export function ThemeToggle({ mode, onModeChange, responsive = false, className }) {
  const quiet = !React.useSyncExternalStore(subscribePreferences, readPreferences, () => false);
  const dark = mode === 'dark';
  const transition = quiet ? { duration: 0 } : SPRING;

  return (
    <Button
      size="sm"
      data-label="visible"
      data-responsive={responsive}
      role="switch"
      aria-checked={dark}
      aria-label="Dark appearance"
      title={`Switch to ${dark ? 'light' : 'dark'} theme`}
      className={cn(
        'v-theme-toggle rounded-full border border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text)] hover:bg-[var(--v-beige)] px-3.5 h-9',
        className
      )}
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        pendingOrigin = { origin: { x: r.left + r.width / 2, y: r.top + r.height / 2 }, time: performance.now() };
        onModeChange(dark ? 'light' : 'dark');
      }}
      data-slot="theme-toggle"
    >
      <svg
        data-slot="theme-toggle-icon"
        viewBox="0 0 24 24"
        width="22"
        height="22"
        fill="none"
        aria-hidden="true"
        focusable="false"
      >
        <motion.g
          initial={false}
          animate={{ rotate: dark ? 45 : 0 }}
          transition={transition}
          style={{ transformOrigin: '12px 12px' }}
        >
          {Array.from({ length: 8 }, (_, i) => (
            <motion.path
              key={i}
              d="M12 1.5V3"
              transform={`rotate(${i * 45} 12 12)`}
              stroke="currentColor"
              strokeWidth="1.6"
              strokeLinecap="round"
              initial={false}
              animate={{ pathLength: dark ? 0 : 1, opacity: dark ? 0 : 1 }}
              transition={{ duration: quiet ? 0 : 0.2, delay: quiet ? 0 : i * 0.015 }}
            />
          ))}
        </motion.g>
        <motion.path
          initial={false}
          d={dark ? MOON : SUN}
          animate={{ d: dark ? MOON : SUN, rotate: dark ? -12 : 0 }}
          transition={transition}
          fill="currentColor"
          style={{ transformOrigin: '12px 12px' }}
        />
      </svg>
      <span className="v-theme-toggle__label">{dark ? 'Dark' : 'Light'}</span>
    </Button>
  );
}
