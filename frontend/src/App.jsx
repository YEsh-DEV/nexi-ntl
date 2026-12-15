import React, { useEffect, useRef, useState } from 'react';
import Lenis from 'lenis';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { applyTheme } from './components/prompt-bond/controls';
import { Navbar } from './components/liquid/Navbar';
import { HeroSection } from './components/liquid/HeroSection';
import { AboutProject } from './components/liquid/AboutProject';
import { SandboxSection } from './components/liquid/SandboxSection';
import { ReviewsSection } from './components/liquid/ReviewsSection';
import { Footer } from './components/liquid/Footer';
import { SmoothCursor } from './components/liquid/SmoothCursor';
import { ScrollOrganisms } from './components/liquid/ScrollOrganisms';
import { OceanWaterLayer } from './components/liquid/OceanWaterLayer';

gsap.registerPlugin(ScrollTrigger);

export function App() {
  const mainRef = useRef(null);
  const [mode, setMode] = useState(() => {
    if (typeof window === 'undefined') return 'light';
    return document.documentElement.dataset.mode === 'dark' ? 'dark' : 'light';
  });
  const [voiceRequestCount, setVoiceRequestCount] = useState(0);

  useEffect(() => {
    if (!document.documentElement.dataset.mode) {
      document.documentElement.dataset.mode = 'light';
    }
    if (!window.location.hash) {
      window.scrollTo(0, 0);
    }

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reducedMotion) return;

    // Single-loop Lenis smooth scroll synchronized with GSAP ScrollTrigger
    const lenis = new Lenis({
      autoRaf: false,
      lerp: 0.085,
      smoothWheel: true,
      wheelMultiplier: 0.95,
    });
    window.__nexiLenis = lenis;

    const onLenisScroll = () => ScrollTrigger.update();
    lenis.on('scroll', onLenisScroll);
    window.addEventListener('scroll', onLenisScroll, { passive: true });

    const onTick = (time) => lenis.raf(time * 1000);
    gsap.ticker.add(onTick);
    gsap.ticker.lagSmoothing(0);

    const onAnchorClick = (e) => {
      const link = e.target instanceof Element ? e.target.closest('a[href^="#"]') : null;
      if (!link) return;
      const hash = link.getAttribute('href');
      if (!hash) return;
      if (hash === '#') {
        e.preventDefault();
        lenis.scrollTo(0, { duration: 1.05 });
        return;
      }
      const target = document.getElementById(hash.slice(1));
      if (target) {
        e.preventDefault();
        lenis.scrollTo(target, { offset: -76, duration: 1.05 });
      }
    };
    document.addEventListener('click', onAnchorClick);

    const refreshTimer = window.setTimeout(() => ScrollTrigger.refresh(), 120);

    return () => {
      window.clearTimeout(refreshTimer);
      document.removeEventListener('click', onAnchorClick);
      window.removeEventListener('scroll', onLenisScroll);
      lenis.off('scroll', onLenisScroll);
      gsap.ticker.remove(onTick);
      lenis.destroy();
      delete window.__nexiLenis;
    };
  }, []);

  const handleModeChange = (nextMode) => {
    setMode(nextMode);
    applyTheme(nextMode);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[var(--v-canvas)] text-[var(--v-text)] selection:bg-[var(--v-pink)] selection:text-[var(--v-on-accent)]">
      <SmoothCursor />
      <ScrollOrganisms />
      <Navbar mode={mode} onModeChange={handleModeChange} />
      <main ref={mainRef} className="relative flex-1 overflow-x-clip">
        <OceanWaterLayer containerRef={mainRef} />
        <HeroSection onStartVoice={() => setVoiceRequestCount((c) => c + 1)} />
        <AboutProject />
        <SandboxSection voiceOpenRequestCount={voiceRequestCount} />
        <ReviewsSection />
      </main>
      <Footer />
    </div>
  );
}

export default App;
