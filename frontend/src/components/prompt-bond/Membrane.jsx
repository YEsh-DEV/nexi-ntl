import React from 'react';
import { createMembraneRenderer } from './membrane-field';
import { cn } from './controls';

function readPalette(element) {
  const style = getComputedStyle(element);
  const read = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
  return {
    tones: [
      read('--v-pink', '#F5B8DB'),
      read('--v-olive', '#9AAB63'),
      read('--v-blue', '#B6CAEB'),
      read('--v-yellow', '#F5D867'),
    ],
    deep: [
      read('--v-pink-deep', '#E09CC1'),
      read('--v-olive-deep', '#808F53'),
      read('--v-blue-deep', '#8BA2C8'),
      read('--v-yellow-deep', '#E8C84D'),
    ],
    paper: read('--v-paper', read('--v-canvas', '#FBF4E6')),
    ink: read('--membrane-ink', '#1a1620'),
    dim: Number(read('--membrane-dim', '0')) || 0,
    glow: Number(read('--membrane-glow', '0')) || 0,
  };
}

/**
 * Decorative living-membrane WebGL surface.
 */
export function Membrane({ ref, onMeasure, className, style, ...props }) {
  const host = React.useRef(null);
  const canvas = React.useRef(null);
  const renderer = React.useRef(null);
  const lastScene = React.useRef(null);
  const size = React.useRef({ width: 1, height: 1 });
  const measure = React.useRef(onMeasure);
  React.useLayoutEffect(() => {
    measure.current = onMeasure;
  }, [onMeasure]);

  React.useImperativeHandle(
    ref,
    () => ({
      draw(scene) {
        lastScene.current = scene;
        renderer.current?.draw(scene);
      },
      size: () => ({ ...size.current }),
      status: () => renderer.current?.status ?? 'fallback',
    }),
    []
  );

  React.useEffect(() => {
    const element = host.current;
    const surface = canvas.current;
    if (!element || !surface) return;

    let current = createMembraneRenderer(surface);
    let measured = null;
    renderer.current = current;

    const repaint = () => {
      if (lastScene.current) current.draw(lastScene.current);
    };
    const resize = () => {
      const width = Math.max(1, element.clientWidth);
      const height = Math.max(1, element.clientHeight);
      const dpr = window.devicePixelRatio || 1;
      if (measured?.width === width && measured?.height === height && measured?.dpr === dpr) return;
      measured = { width, height, dpr };
      size.current = { width, height };
      current.resize(width, height, dpr);
      element.dataset.renderer = current.status;
      measure.current?.({ width, height });
      repaint();
    };
    const recolor = () => {
      current.setPalette(readPalette(element));
      repaint();
    };
    current.setPalette(readPalette(element));

    const observer = new ResizeObserver(resize);
    observer.observe(element);
    const fontsChanged = () => {
      measured = null;
      resize();
    };
    document.fonts?.addEventListener('loadingdone', fontsChanged);

    const theme = new MutationObserver(recolor);
    theme.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-mode', 'data-skin', 'class'],
    });
    window.addEventListener('v-theme', recolor);
    window.addEventListener('v-palette', recolor);

    const lost = (event) => {
      event.preventDefault();
      element.dataset.renderer = 'lost';
    };
    const restored = () => {
      current.dispose();
      current = createMembraneRenderer(surface);
      measured = null;
      renderer.current = current;
      current.setPalette(readPalette(element));
      resize();
    };
    surface.addEventListener('webglcontextlost', lost);
    surface.addEventListener('webglcontextrestored', restored);
    resize();

    return () => {
      observer.disconnect();
      theme.disconnect();
      document.fonts?.removeEventListener('loadingdone', fontsChanged);
      window.removeEventListener('v-theme', recolor);
      window.removeEventListener('v-palette', recolor);
      surface.removeEventListener('webglcontextlost', lost);
      surface.removeEventListener('webglcontextrestored', restored);
      current.dispose();
      renderer.current = null;
    };
  }, []);

  return (
    <div
      {...props}
      ref={host}
      data-slot="membrane"
      aria-hidden="true"
      className={cn('v-membrane', className)}
      style={{ position: 'relative', pointerEvents: 'none', ...style }}
    >
      <canvas
        ref={canvas}
        data-slot="membrane-canvas"
        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', display: 'block' }}
      />
    </div>
  );
}
