import React, { useEffect, useId, useState } from 'react';
import { motion } from 'motion/react';
import { cn } from '../prompt-bond/controls';

export function AnimatedBeam({
  className,
  containerRef,
  fromRef,
  toRef,
  curvature = 0,
  edgeToEdge = false,
  refreshSignal = 0,
  reverse = false,
  duration = 4.5,
  delay = 0,
  pathColor = 'currentColor',
  pathWidth = 1.6,
  pathOpacity = 0.2,
  gradientStartColor = '#F0A4CC',
  gradientStopColor = '#95BAE8',
  startXOffset = 0,
  startYOffset = 0,
  endXOffset = 0,
  endYOffset = 0,
}) {
  const id = useId();
  const [pathD, setPathD] = useState('');
  const [svgSize, setSvgSize] = useState({ width: 0, height: 0 });

  const coords = reverse
    ? { x1: ['90%', '-10%'], x2: ['100%', '0%'], y1: ['0%', '0%'], y2: ['0%', '0%'] }
    : { x1: ['10%', '110%'], x2: ['0%', '100%'], y1: ['0%', '0%'], y2: ['0%', '0%'] };

  useEffect(() => {
    const update = () => {
      if (!containerRef?.current || !fromRef?.current || !toRef?.current) return;
      const cRect = containerRef.current.getBoundingClientRect();
      const aRect = fromRef.current.getBoundingClientRect();
      const bRect = toRef.current.getBoundingClientRect();

      setSvgSize({ width: cRect.width, height: cRect.height });

      const sx =
        (edgeToEdge ? aRect.right - cRect.left : aRect.left - cRect.left + aRect.width / 2) +
        startXOffset;
      const sy = aRect.top - cRect.top + aRect.height / 2 + startYOffset;
      const ex =
        (edgeToEdge ? bRect.left - cRect.left : bRect.left - cRect.left + bRect.width / 2) +
        endXOffset;
      const ey = bRect.top - cRect.top + bRect.height / 2 + endYOffset;
      const cx = (sx + ex) / 2;
      const cy = (sy + ey) / 2 - curvature;

      setPathD(`M ${sx},${sy} Q ${cx},${cy} ${ex},${ey}`);
    };

    const observer = new ResizeObserver(update);
    if (containerRef?.current) observer.observe(containerRef.current);
    if (fromRef?.current) observer.observe(fromRef.current);
    if (toRef?.current) observer.observe(toRef.current);
    update();
    const raf = requestAnimationFrame(update);
    window.addEventListener('resize', update, { passive: true });
    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      window.removeEventListener('resize', update);
    };
  }, [
    containerRef,
    fromRef,
    toRef,
    curvature,
    edgeToEdge,
    refreshSignal,
    startXOffset,
    startYOffset,
    endXOffset,
    endYOffset,
  ]);

  return (
    <svg
      fill="none"
      width={svgSize.width}
      height={svgSize.height}
      viewBox={`0 0 ${Math.max(1, svgSize.width)} ${Math.max(1, svgSize.height)}`}
      className={cn('pointer-events-none absolute top-0 left-0 transform-gpu stroke-2', className)}
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path d={pathD} stroke={pathColor} strokeWidth={pathWidth} strokeOpacity={pathOpacity} strokeLinecap="round" />
      <path
        d={pathD}
        strokeWidth={pathWidth + 0.6}
        stroke={`url(#${id})`}
        strokeOpacity="1"
        strokeLinecap="round"
      />
      <defs>
        <motion.linearGradient
          id={id}
          gradientUnits="userSpaceOnUse"
          initial={{ x1: '0%', x2: '0%', y1: '0%', y2: '0%' }}
          animate={{
            x1: coords.x1,
            x2: coords.x2,
            y1: coords.y1,
            y2: coords.y2,
          }}
          transition={{
            delay,
            duration,
            ease: [0.16, 1, 0.3, 1],
            repeat: Infinity,
            repeatDelay: 0,
          }}
        >
          <stop stopColor={gradientStartColor} stopOpacity="0" />
          <stop stopColor={gradientStartColor} />
          <stop offset="35%" stopColor={gradientStopColor} />
          <stop offset="100%" stopColor={gradientStopColor} stopOpacity="0" />
        </motion.linearGradient>
      </defs>
    </svg>
  );
}
