import React, { useEffect, useRef, useState } from 'react';
import { motion, useSpring } from 'motion/react';

const DESKTOP_POINTER_QUERY = '(any-hover: hover) and (any-pointer: fine)';
const INTERACTIVE_SELECTOR =
  'a, button, summary, label, [role="button"], input, textarea, select, .thing, .sky-toggle, .sky-toggle__container';

const CURSOR_HIDE_CSS = `
:root.nexi-smooth-cursor-active,
:root.nexi-smooth-cursor-active body,
:root.nexi-smooth-cursor-active *,
:root.nexi-smooth-cursor-active *::before,
:root.nexi-smooth-cursor-active *::after,
:root.nexi-smooth-cursor-active :is(a, button, summary, label, input, textarea, select, [role="button"], .cursor-pointer, .sky-toggle, .sky-toggle__container, .bond-scene button, .prompt-story .thing, .prompt-story .thing[data-dragging="true"], svg, svg *),
:root.nexi-smooth-cursor-active :is(a, button, summary, label, input, textarea, select, [role="button"], .cursor-pointer, .sky-toggle, .sky-toggle__container, .bond-scene button, .prompt-story .thing):is(:hover, :focus, :focus-visible, :active) {
  cursor: none !important;
}
`;

function ThemeCursorSVG({ isInteractive = false }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      width={44}
      height={48}
      viewBox="0 0 50 54"
      fill="none"
      style={{ transform: 'scale(0.56)' }}
    >
      <g filter="url(#nexi_smooth_cursor_shadow)">
        <path
          d="M42.6817 41.1495L27.5103 6.79925C26.7269 5.02557 24.2082 5.02558 23.3927 6.79925L7.59814 41.1495C6.75833 42.9759 8.52712 44.8902 10.4125 44.1954L24.3757 39.0496C24.8829 38.8627 25.4385 38.8627 25.9422 39.0496L39.8121 44.1954C41.6849 44.8902 43.4884 42.9759 42.6817 41.1495Z"
          style={{
            fill: isInteractive ? 'var(--v-blue, #95BAE8)' : 'var(--v-pink, #F0A4CC)',
            transition: 'fill 160ms ease',
          }}
        />
        <path
          d="M43.7146 40.6933L28.5431 6.34306C27.3556 3.65428 23.5772 3.69516 22.3668 6.32755L6.57226 40.6778C5.3134 43.4156 7.97238 46.298 10.803 45.2549L24.7662 40.109C25.0221 40.0147 25.2999 40.0156 25.5494 40.1082L39.4193 45.254C42.2261 46.2953 44.9254 43.4347 43.7146 40.6933Z"
          style={{ stroke: 'var(--v-ink, #26282d)' }}
          strokeWidth={2.4}
        />
      </g>
      <defs>
        <filter
          id="nexi_smooth_cursor_shadow"
          x={0.602397}
          y={0.952444}
          width={49.0584}
          height={52.428}
          filterUnits="userSpaceOnUse"
          colorInterpolationFilters="sRGB"
        >
          <feFlood floodOpacity={0} result="BackgroundImageFix" />
          <feColorMatrix
            in="SourceAlpha"
            type="matrix"
            values="0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 127 0"
            result="hardAlpha"
          />
          <feOffset dy={2.4} />
          <feGaussianBlur stdDeviation={2.6} />
          <feComposite in2="hardAlpha" operator="out" />
          <feColorMatrix type="matrix" values="0 0 0 0 0.584 0 0 0 0 0.729 0 0 0 0 0.91 0 0 0 0.45 0" />
          <feBlend mode="normal" in2="BackgroundImageFix" result="effect1_dropShadow_nexi" />
          <feBlend mode="normal" in="SourceGraphic" in2="effect1_dropShadow_nexi" result="shape" />
        </filter>
      </defs>
    </svg>
  );
}

/** Smooth spring-physics cursor adapted from @magicui/smooth-cursor in NEXi pink/blue palette. */
export function SmoothCursor({
  cursor,
  springConfig = {
    damping: 42,
    stiffness: 480,
    mass: 0.75,
    restDelta: 0.001,
  },
}) {
  const lastMousePos = useRef({ x: 0, y: 0 });
  const velocity = useRef({ x: 0, y: 0 });
  const lastUpdateTime = useRef(Date.now());
  const previousAngle = useRef(0);
  const accumulatedRotation = useRef(0);
  const [isEnabled, setIsEnabled] = useState(false);
  const [isVisible, setIsVisible] = useState(false);
  const [isInteractive, setIsInteractive] = useState(false);

  const cursorX = useSpring(0, springConfig);
  const cursorY = useSpring(0, springConfig);
  const rotation = useSpring(0, { ...springConfig, damping: 60, stiffness: 320 });
  const scale = useSpring(1, { ...springConfig, stiffness: 520, damping: 34 });

  useEffect(() => {
    const mq = window.matchMedia(DESKTOP_POINTER_QUERY);
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    const update = () => {
      const active = mq.matches && !reduced.matches;
      setIsEnabled(active);
      if (!active) setIsVisible(false);
    };
    update();
    mq.addEventListener('change', update);
    reduced.addEventListener('change', update);
    return () => {
      mq.removeEventListener('change', update);
      reduced.removeEventListener('change', update);
    };
  }, []);

  useEffect(() => {
    if (!isEnabled) return;
    let timeout = null;

    const smoothMove = (e) => {
      if (e.pointerType === 'touch') return;
      setIsVisible(true);

      const now = Date.now();
      const dt = now - lastUpdateTime.current;
      const pos = { x: e.clientX, y: e.clientY };

      if (dt > 0) {
        velocity.current = {
          x: (pos.x - lastMousePos.current.x) / dt,
          y: (pos.y - lastMousePos.current.y) / dt,
        };
      }
      lastUpdateTime.current = now;
      lastMousePos.current = pos;

      const speed = Math.hypot(velocity.current.x, velocity.current.y);
      cursorX.set(pos.x);
      cursorY.set(pos.y);

      if (speed > 0.1) {
        const currentAngle = Math.atan2(velocity.current.y, velocity.current.x) * (180 / Math.PI) + 90;
        let angleDiff = currentAngle - previousAngle.current;
        if (angleDiff > 180) angleDiff -= 360;
        if (angleDiff < -180) angleDiff += 360;
        accumulatedRotation.current += angleDiff;
        rotation.set(accumulatedRotation.current);
        previousAngle.current = currentAngle;
        scale.set(0.92);
        if (timeout) clearTimeout(timeout);
        timeout = setTimeout(() => scale.set(1), 130);
      }
    };

    let rafId = 0;
    const onMove = (e) => {
      if (e.pointerType === 'touch' || rafId) return;
      rafId = requestAnimationFrame(() => {
        smoothMove(e);
        rafId = 0;
      });
    };

    const onPointerOver = (e) => {
      if (e.pointerType === 'touch') return;
      const target = e.target instanceof Element ? e.target.closest(INTERACTIVE_SELECTOR) : null;
      const interactive = Boolean(target);
      setIsInteractive(interactive);
      scale.set(interactive ? 1.12 : 1);
    };

    const onPointerLeaveWindow = () => setIsVisible(false);

    document.documentElement.classList.add('nexi-smooth-cursor-active');
    document.documentElement.style.setProperty('cursor', 'none', 'important');
    document.body.style.setProperty('cursor', 'none', 'important');
    window.addEventListener('pointermove', onMove, { passive: true });
    document.addEventListener('pointerover', onPointerOver, { passive: true });
    document.documentElement.addEventListener('mouseleave', onPointerLeaveWindow, { passive: true });
    return () => {
      window.removeEventListener('pointermove', onMove);
      document.removeEventListener('pointerover', onPointerOver);
      document.documentElement.removeEventListener('mouseleave', onPointerLeaveWindow);
      document.documentElement.classList.remove('nexi-smooth-cursor-active');
      document.documentElement.style.removeProperty('cursor');
      document.body.style.removeProperty('cursor');
      if (rafId) cancelAnimationFrame(rafId);
      if (timeout) clearTimeout(timeout);
    };
  }, [cursorX, cursorY, rotation, scale, isEnabled]);

  if (!isEnabled) return null;

  return (
    <>
      <style>{CURSOR_HIDE_CSS}</style>
      <motion.div
        aria-hidden="true"
        style={{
          position: 'fixed',
          left: cursorX,
          top: cursorY,
          translateX: '-50%',
          translateY: '-50%',
          rotate: rotation,
          scale,
          zIndex: 9999,
          pointerEvents: 'none',
          willChange: 'transform',
        }}
        initial={false}
        animate={{ opacity: isVisible ? 1 : 0 }}
        transition={{ duration: 0.15 }}
      >
        {cursor || <ThemeCursorSVG isInteractive={isInteractive} />}
      </motion.div>
    </>
  );
}

export default SmoothCursor;
