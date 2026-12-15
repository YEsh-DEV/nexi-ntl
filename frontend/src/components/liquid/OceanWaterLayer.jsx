import React, { useEffect, useRef } from 'react';

const NUM_COLS = 80;

// Hollow specular water bubbles (pink & blue) that rise continuously through the water column
const AMBIENT_BUBBLES = Array.from({ length: 44 }, (_, i) => ({
  xFrac: ((i * 0.173 + 0.03) % 0.94) + 0.03,
  ySeed: (i * 0.119) % 1,
  r: 2.8 + (i % 5) * 1.3,
  speed: 0.026 + (i % 6) * 0.006,
  wobbleAmp: 6 + (i % 4) * 3.4,
  wobbleFreq: 0.9 + (i % 3) * 0.35,
  phase: i * 1.37,
  pink: i % 2 === 0,
  parallax: 0.16 + (i % 4) * 0.05,
}));

/**
 * Full-main liquid ocean layer spanning #hero -> #about -> #sandbox -> #reviews
 * and stopping cleanly at the Footer shoreline arch.
 * Uses a viewport-sized sticky Canvas2D inside an overflow-hidden <main> wrapper
 * for constant 60fps performance regardless of page height.
 */
export function OceanWaterLayer({ containerRef }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef?.current;
    if (!canvas || !container) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
    let isDark = document.documentElement.dataset.mode === 'dark';
    let inView = true;
    let width = 0;
    let height = 0;
    let dpr = 1;

    const heights = new Float32Array(NUM_COLS);
    const velocities = new Float32Array(NUM_COLS);
    const leftDeltas = new Float32Array(NUM_COLS);
    const rightDeltas = new Float32Array(NUM_COLS);
    const burstBubbles = [];

    const resize = () => {
      dpr = Math.min(2, window.devicePixelRatio || 1);
      width = Math.max(1, window.innerWidth);
      height = Math.max(1, window.innerHeight);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const splashAt = (normX, impulse) => {
      if (reducedMotion.matches) return;
      const idx = Math.max(1, Math.min(NUM_COLS - 2, Math.round(normX * (NUM_COLS - 1))));
      velocities[idx] += impulse;
      velocities[idx - 1] += impulse * 0.55;
      velocities[idx + 1] += impulse * 0.55;
    };

    resize();
    splashAt(0.28, -5.0);
    splashAt(0.72, 4.6);

    const modeObs = new MutationObserver(() => {
      isDark = document.documentElement.dataset.mode === 'dark';
    });
    modeObs.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-mode'],
    });

    const io = new IntersectionObserver(
      ([entry]) => {
        inView = entry?.isIntersecting ?? true;
      },
      { threshold: 0.01 }
    );
    io.observe(container);

    let lastNormX = -1;
    const onPointerMove = (e) => {
      const mainRect = container.getBoundingClientRect();
      if (e.clientY < mainRect.top || e.clientY > mainRect.bottom) return;
      const nx = e.clientX / Math.max(1, width);
      if (nx < 0 || nx > 1) return;
      if (lastNormX >= 0 && Math.abs(nx - lastNormX) > 0.008) {
        const dir = Math.sign(nx - lastNormX) || 1;
        splashAt(nx, Math.min(3.2, Math.abs(nx - lastNormX) * 68) * -0.9 * dir);
      }
      lastNormX = nx;
    };

    const onPointerDown = (e) => {
      const mainRect = container.getBoundingClientRect();
      if (e.clientY < mainRect.top || e.clientY > mainRect.bottom) return;
      const nx = e.clientX / Math.max(1, width);
      if (nx >= 0 && nx <= 1) splashAt(nx, 7.8);

      if (reducedMotion.matches) return;
      // Spawn a tiny celebratory cluster of translucent pink/blue water bubbles on click
      const count = 5;
      for (let i = 0; i < count; i++) {
        burstBubbles.push({
          x: e.clientX + (Math.random() - 0.5) * 24,
          y: e.clientY + (Math.random() - 0.5) * 14,
          vy: 36 + Math.random() * 34,
          vx: (Math.random() - 0.5) * 16,
          r: 2.5 + Math.random() * 4.5,
          life: 0,
          maxLife: 1.5 + Math.random() * 0.9,
          pink: i % 2 === 0,
          phase: Math.random() * Math.PI * 2,
        });
      }
      if (burstBubbles.length > 40) burstBubbles.splice(0, burstBubbles.length - 40);
    };

    window.addEventListener('resize', resize, { passive: true });
    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('pointerdown', onPointerDown, { passive: true });

    const startTime = performance.now();
    let lastTime = startTime;
    let raf = 0;

    const drawGlassBubble = (bx, by, r, pink, alphaScale) => {
      const rgb = pink ? '240, 164, 204' : '149, 186, 232';
      const fillAlpha = (isDark ? 0.08 : 0.11) * alphaScale;
      const strokeAlpha = (isDark ? 0.34 : 0.42) * alphaScale;
      const glintAlpha = (isDark ? 0.42 : 0.68) * alphaScale;

      ctx.beginPath();
      ctx.arc(bx, by, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(${rgb}, ${fillAlpha.toFixed(3)})`;
      ctx.fill();
      ctx.lineWidth = Math.max(0.85, r * 0.16);
      ctx.strokeStyle = `rgba(${rgb}, ${strokeAlpha.toFixed(3)})`;
      ctx.stroke();

      // Delicate specular highlight arc so bubbles read cleanly as water bubbles
      if (r >= 2.8) {
        ctx.beginPath();
        ctx.arc(bx, by, r * 0.62, -Math.PI * 0.82, -Math.PI * 0.42);
        ctx.lineWidth = Math.max(0.75, r * 0.15);
        ctx.lineCap = 'round';
        ctx.strokeStyle = `rgba(255, 255, 255, ${glintAlpha.toFixed(3)})`;
        ctx.stroke();
      }
    };

    const drawWaveBand = (surfaceY, bottomY, waveOffset, ampScale, fillGrad, strokeStyle, strokeWidth) => {
      const stepX = width / (NUM_COLS - 1);
      const pts = new Array(NUM_COLS);
      for (let i = 0; i < NUM_COLS; i++) {
        const x = i * stepX;
        const ambient =
          Math.sin(i * 0.24 + waveOffset) * 4.6 * ampScale +
          Math.cos(i * 0.13 - waveOffset * 0.72) * 2.8 * ampScale;
        const y = Math.min(bottomY, surfaceY + heights[i] * ampScale + ambient);
        pts[i] = { x, y };
      }

      ctx.beginPath();
      ctx.moveTo(0, bottomY);
      ctx.lineTo(pts[0].x, pts[0].y);
      for (let i = 0; i < NUM_COLS - 1; i++) {
        const midX = (pts[i].x + pts[i + 1].x) * 0.5;
        const midY = (pts[i].y + pts[i + 1].y) * 0.5;
        ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
      }
      ctx.lineTo(pts[NUM_COLS - 1].x, pts[NUM_COLS - 1].y);
      ctx.lineTo(width, bottomY);
      ctx.closePath();
      ctx.fillStyle = fillGrad;
      ctx.fill();

      if (strokeStyle && surfaceY > -24) {
        ctx.beginPath();
        ctx.moveTo(pts[0].x, pts[0].y);
        for (let i = 0; i < NUM_COLS - 1; i++) {
          const midX = (pts[i].x + pts[i + 1].x) * 0.5;
          const midY = (pts[i].y + pts[i + 1].y) * 0.5;
          ctx.quadraticCurveTo(pts[i].x, pts[i].y, midX, midY);
        }
        ctx.lineTo(pts[NUM_COLS - 1].x, pts[NUM_COLS - 1].y);
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = strokeWidth;
        ctx.stroke();
      }
    };

    const tick = (now) => {
      const dt = Math.min(0.032, Math.max(0.004, (now - lastTime) / 1000));
      lastTime = now;

      if (inView && !document.hidden) {
        const elapsed = (now - startTime) / 1000;
        const mainRect = container.getBoundingClientRect();
        const waterBottom = Math.min(height, Math.max(0, mainRect.bottom));

        ctx.clearRect(0, 0, width, height);

        if (waterBottom > 2) {
          // Rise smoothly from hero bottom up to yacht Navbar bottom edge (~66-70px) on initial load
          const fillProgress = reducedMotion.matches
            ? 1
            : 1 - Math.pow(1 - Math.min(1, elapsed / 1.45), 3);
          const navWaterline = width < 640 ? 64 : 68;
          const heroBaseHeight = Math.min(height, Math.max(420, height * 0.92));
          const initialSurface = heroBaseHeight - fillProgress * Math.max(120, heroBaseHeight - navWaterline);
          const surfaceY = mainRect.top + initialSurface;

          // Update 1D spring surface columns
          if (!reducedMotion.matches) {
            const tension = 0.024;
            const damping = 0.036;
            const spread = 0.22;
            const stepScale = dt * 60;

            for (let i = 0; i < NUM_COLS; i++) {
              const accel = -tension * heights[i] - damping * velocities[i];
              velocities[i] += accel * stepScale;
              heights[i] += velocities[i] * stepScale;
            }

            for (let pass = 0; pass < 2; pass++) {
              for (let i = 0; i < NUM_COLS; i++) {
                if (i > 0) {
                  leftDeltas[i] = spread * (heights[i] - heights[i - 1]);
                  velocities[i - 1] += leftDeltas[i];
                }
                if (i < NUM_COLS - 1) {
                  rightDeltas[i] = spread * (heights[i] - heights[i + 1]);
                  velocities[i + 1] += rightDeltas[i];
                }
              }
              for (let i = 0; i < NUM_COLS; i++) {
                if (i > 0) heights[i - 1] += leftDeltas[i];
                if (i < NUM_COLS - 1) heights[i + 1] += rightDeltas[i];
              }
            }
          }

          // Subtle depth shift while preserving crisp ocean presence across all main sections
          const depthRatio = Math.min(1, Math.max(0, -mainRect.top / Math.max(1, height * 3)));
          const topVisibleY = Math.max(-24, surfaceY);

          // Back pink-tinted translucent layer
          const backGrad = ctx.createLinearGradient(0, Math.max(0, topVisibleY), 0, waterBottom);
          if (isDark) {
            backGrad.addColorStop(0, `rgba(240, 164, 204, ${(0.18 - depthRatio * 0.03).toFixed(3)})`);
            backGrad.addColorStop(0.55, `rgba(149, 186, 232, ${(0.14 - depthRatio * 0.02).toFixed(3)})`);
            backGrad.addColorStop(1, 'rgba(149, 186, 232, 0.12)');
          } else {
            backGrad.addColorStop(0, `rgba(240, 164, 204, ${(0.23 - depthRatio * 0.04).toFixed(3)})`);
            backGrad.addColorStop(0.55, `rgba(149, 186, 232, ${(0.19 - depthRatio * 0.03).toFixed(3)})`);
            backGrad.addColorStop(1, 'rgba(149, 186, 232, 0.16)');
          }

          drawWaveBand(
            surfaceY + 6,
            waterBottom,
            elapsed * 1.15 + 1.8,
            0.74,
            backGrad,
            isDark ? 'rgba(240, 164, 204, 0.34)' : 'rgba(240, 164, 204, 0.46)',
            1.2
          );

          // Front sky-blue translucent ocean wash
          const frontGrad = ctx.createLinearGradient(0, Math.max(0, topVisibleY), 0, waterBottom);
          if (isDark) {
            frontGrad.addColorStop(0, `rgba(149, 186, 232, ${(0.24 - depthRatio * 0.04).toFixed(3)})`);
            frontGrad.addColorStop(0.5, `rgba(149, 186, 232, ${(0.18 - depthRatio * 0.03).toFixed(3)})`);
            frontGrad.addColorStop(1, 'rgba(240, 164, 204, 0.14)');
          } else {
            frontGrad.addColorStop(0, `rgba(149, 186, 232, ${(0.29 - depthRatio * 0.05).toFixed(3)})`);
            frontGrad.addColorStop(0.5, `rgba(149, 186, 232, ${(0.23 - depthRatio * 0.04).toFixed(3)})`);
            frontGrad.addColorStop(1, 'rgba(240, 164, 204, 0.18)');
          }

          const meniscusStroke = ctx.createLinearGradient(0, 0, width, 0);
          if (isDark) {
            meniscusStroke.addColorStop(0, 'rgba(240, 164, 204, 0.50)');
            meniscusStroke.addColorStop(0.5, 'rgba(149, 186, 232, 0.62)');
            meniscusStroke.addColorStop(1, 'rgba(240, 164, 204, 0.50)');
          } else {
            meniscusStroke.addColorStop(0, 'rgba(240, 164, 204, 0.65)');
            meniscusStroke.addColorStop(0.5, 'rgba(149, 186, 232, 0.78)');
            meniscusStroke.addColorStop(1, 'rgba(240, 164, 204, 0.65)');
          }

          drawWaveBand(surfaceY, waterBottom, elapsed * 1.45, 1, frontGrad, meniscusStroke, 1.8);

          // Gentle yacht-hull wake shimmer along the top waterline directly under the Navbar
          if (surfaceY > -10 && surfaceY < height * 0.45 && fillProgress > 0.85) {
            const wakeY = surfaceY + 4;
            const hullHalf = Math.min(240, width * 0.24);
            const wakeGrad = ctx.createLinearGradient(width * 0.5 - hullHalf, wakeY, width * 0.5 + hullHalf, wakeY);
            wakeGrad.addColorStop(0, 'rgba(255,255,255,0)');
            wakeGrad.addColorStop(0.25, isDark ? 'rgba(240,164,204,0.22)' : 'rgba(255,255,255,0.48)');
            wakeGrad.addColorStop(0.5, isDark ? 'rgba(149,186,232,0.30)' : 'rgba(255,255,255,0.65)');
            wakeGrad.addColorStop(0.75, isDark ? 'rgba(240,164,204,0.22)' : 'rgba(255,255,255,0.48)');
            wakeGrad.addColorStop(1, 'rgba(255,255,255,0)');
            ctx.beginPath();
            ctx.moveTo(width * 0.5 - hullHalf, wakeY);
            ctx.quadraticCurveTo(width * 0.5, wakeY + 4 + Math.sin(elapsed * 2.1) * 1.6, width * 0.5 + hullHalf, wakeY);
            ctx.strokeStyle = wakeGrad;
            ctx.lineWidth = 1.6;
            ctx.stroke();
          }

          // Rising hollow pink & blue glass water bubbles strictly inside water bounds
          if (!reducedMotion.matches && fillProgress > 0.25) {
            const waterStart = Math.max(0, surfaceY + 8);
            const span = waterBottom - waterStart;
            if (span > 24) {
              const scrollShift = Math.max(0, -mainRect.top);
              for (let i = 0; i < AMBIENT_BUBBLES.length; i++) {
                const b = AMBIENT_BUBBLES[i];
                const rawProg = (b.ySeed + elapsed * b.speed + (scrollShift * b.parallax) / height) % 1;
                const by = waterBottom - rawProg * span;
                if (by <= waterStart + 4 || by >= waterBottom - 4) continue;
                const bx = b.xFrac * width + Math.sin(elapsed * b.wobbleFreq + b.phase) * b.wobbleAmp;
                const edgeFade = Math.sin(rawProg * Math.PI);
                drawGlassBubble(bx, by, b.r, b.pink, edgeFade * 0.95);
              }
            }
          }

          // Interactive click-burst bubbles
          for (let i = burstBubbles.length - 1; i >= 0; i--) {
            const bb = burstBubbles[i];
            bb.life += dt;
            if (bb.life >= bb.maxLife) {
              burstBubbles.splice(i, 1);
              continue;
            }
            bb.y -= bb.vy * dt;
            bb.x += bb.vx * dt + Math.sin(bb.life * 6 + bb.phase) * 0.35;
            if (bb.y > surfaceY + 4 && bb.y < waterBottom) {
              const alpha = 1 - bb.life / bb.maxLife;
              drawGlassBubble(bb.x, bb.y, bb.r, bb.pink, alpha);
            }
          }
        }
      }

      raf = requestAnimationFrame(tick);
    };

    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      modeObs.disconnect();
      io.disconnect();
      window.removeEventListener('resize', resize);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerdown', onPointerDown);
    };
  }, [containerRef]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-[1] block w-full h-[100dvh]"
    />
  );
}

export default OceanWaterLayer;
