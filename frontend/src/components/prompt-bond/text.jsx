import React from 'react';
import { animate } from 'motion';
import { cn, useMotionVisibility } from './controls';

export function TextReveal({
  text,
  as: Tag = 'span',
  stagger = 35,
  duration = 480,
  className,
  ...props
}) {
  const host = React.useRef(null);
  const [mounted, setMounted] = React.useState(null);
  const setHost = React.useCallback((el) => {
    host.current = el;
    setMounted(el);
  }, []);
  const { enabled, inView } = useMotionVisibility(host, mounted);
  const played = React.useRef(null);

  React.useEffect(() => {
    if (!inView || !host.current || played.current === text) return;
    played.current = text;
    if (!enabled) return;
    const words = Array.from(host.current.querySelectorAll('[data-reveal-unit]'));
    if (!words.length) return;
    const step = Math.min(stagger / 1000, 0.6 / Math.max(1, words.length - 1));
    const controls = animate(
      words,
      {
        '--reveal-opacity': [0, 1],
        '--reveal-y': ['0.28em', '0em'],
        '--reveal-blur': ['5px', '0px'],
      },
      { duration: duration / 1000, delay: (i) => i * step, ease: [0.2, 0.65, 0.25, 1] }
    );
    return () => {
      controls.stop();
      const live = words.filter((word) => word.isConnected);
      if (live.length) {
        animate(
          live,
          { '--reveal-opacity': 1, '--reveal-y': '0em', '--reveal-blur': '0px' },
          { duration: 0 }
        );
      }
    };
  }, [text, enabled, inView, duration, stagger]);

  return (
    <Tag
      {...props}
      ref={setHost}
      data-slot="text-reveal"
      data-reveal-variant="soften"
      data-reveal-split="word"
      data-motion-quiet={!enabled || !inView}
      className={cn('v-text-reveal', className)}
    >
      <span className="v-text-reveal__accessible">{text}</span>
      <span aria-hidden="true" data-reveal-visual="">
        {text.split(/(\s+)/).map((word, i) =>
          !word || /^\s+$/.test(word) ? (
            word
          ) : (
            <span key={i} data-reveal-word="" data-reveal-unit="">
              {word}
            </span>
          )
        )}
      </span>
    </Tag>
  );
}

const bounded = (value, min, max, fallback) =>
  Number.isFinite(value) ? Math.max(min, Math.min(max, value)) : fallback;

const graphemes = (text) =>
  Array.from(new Intl.Segmenter(undefined, { granularity: 'grapheme' }).segment(text), (s) => s.segment);

function proximityWeight(distance, radius, from, to) {
  const p = 1 - bounded(distance / bounded(radius, 1, 1000, 120), 0, 1, 1);
  return from + (to - from) * p * p * (3 - 2 * p);
}

export function VariableProximity({
  text,
  paused = false,
  radius = 150,
  fromWeight = 350,
  toWeight = 800,
  className,
}) {
  const host = React.useRef(null);
  const { enabled, inView } = useMotionVisibility(host);
  const running = enabled && inView && !paused;
  const frameRef = React.useRef(0);
  const point = React.useRef(null);
  const from = bounded(fromWeight, 200, 800, 350);
  const to = bounded(toWeight, 200, 800, 800);

  const paint = React.useCallback(() => {
    host.current?.querySelectorAll('[data-proximity-letter]').forEach((letter) => {
      const r = letter.getBoundingClientRect();
      const distance =
        point.current && running
          ? Math.hypot(point.current.x - r.x - r.width / 2, point.current.y - r.y - r.height / 2)
          : Infinity;
      letter.style.fontVariationSettings = `"wght" ${proximityWeight(distance, radius, from, to)}, "wdth" 100`;
    });
  }, [running, radius, from, to]);

  React.useEffect(() => {
    paint();
    return () => cancelAnimationFrame(frameRef.current);
  }, [paint, text]);

  return (
    <div
      ref={host}
      data-slot="variable-proximity"
      data-variant="weight"
      data-size="default"
      data-running={running}
      className={cn('v-variable-proximity', className)}
      onPointerMove={(e) => {
        if (e.pointerType === 'touch' || !running) return;
        point.current = { x: e.clientX, y: e.clientY };
        cancelAnimationFrame(frameRef.current);
        frameRef.current = requestAnimationFrame(paint);
      }}
      onPointerLeave={() => {
        point.current = null;
        paint();
      }}
    >
      <span className="v-variable-proximity__accessible">{text}</span>
      <span aria-hidden="true" className="v-variable-proximity__line">
        {text.split(/(\s+)/).map((word, i) =>
          /^\s+$/.test(word) ? (
            word
          ) : (
            <span className="v-variable-proximity__word" key={i}>
              {graphemes(word).map((char, j) => (
                <span
                  key={j}
                  data-proximity-letter=""
                  style={{ fontVariationSettings: `"wght" ${from}, "wdth" 100` }}
                >
                  {char}
                </span>
              ))}
            </span>
          )
        )}
      </span>
    </div>
  );
}
