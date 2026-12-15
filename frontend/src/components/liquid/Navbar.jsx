import React, { useEffect, useRef, useState } from 'react';
import { ArrowRight, Menu, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { cn } from '../prompt-bond/controls';
import { SkyToggle } from './SkyToggle';

const LINKS = [
  { id: 'about', label: 'Overview', href: '#about' },
  { id: 'sandbox', label: 'Live Sandbox', href: '#sandbox' },
  { id: 'reviews', label: 'Peer Reviews', href: '#reviews' },
];

export const Navbar = ({ mode = 'light', onModeChange = () => {} }) => {
  const headerRef = useRef(null);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [scrollProgress, setScrollProgress] = useState(0);
  const [activeId, setActiveId] = useState('about');
  const [hoveredId, setHoveredId] = useState(null);

  const closeMenu = () => setMobileOpen(false);
  const toggleMenu = () => setMobileOpen((open) => !open);

  // Buoyant boat/yacht rocking across all watered sections, settling smoothly at Footer shore
  useEffect(() => {
    const header = headerRef.current;
    if (!header) return;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
    if (reduced.matches) return;

    let raf = 0;
    const start = performance.now();
    const tick = (now) => {
      if (!document.hidden) {
        const t = (now - start) / 1000;
        const footer = document.querySelector('footer');
        const footerDist = footer
          ? Math.max(0, footer.getBoundingClientRect().top - window.innerHeight * 0.65)
          : 1000;
        const buoyancy = Math.min(1, footerDist / 260);
        if (buoyancy > 0.01) {
          const yBob = Math.sin(t * 1.45) * 2.8 * buoyancy;
          const rot = Math.cos(t * 1.05) * 0.36 * buoyancy;
          header.style.transform = `translate3d(0, ${yBob.toFixed(2)}px, 0) rotate(${rot.toFixed(3)}deg)`;
        } else if (header.style.transform) {
          header.style.transform = '';
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(raf);
      if (header) header.style.transform = '';
    };
  }, []);

  // Track scroll progress smoothly across main sections
  useEffect(() => {
    const onScroll = () => {
      const y = window.scrollY;
      const docH = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      setScrollProgress(Math.min(1, Math.max(0, y / docH)));
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    const sections = LINKS.map((l) => document.getElementById(l.id)).filter(Boolean);
    if (!sections.length) return;
    const obs = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            setActiveId(entry.target.id);
          }
        }
      },
      { rootMargin: '-35% 0px -45% 0px', threshold: 0.01 }
    );
    sections.forEach((s) => obs.observe(s));
    return () => obs.disconnect();
  }, []);

  const currentHighlight = hoveredId ?? activeId;

  return (
    <div className="fixed top-0 left-0 right-0 z-40 w-full pointer-events-none pt-3 sm:pt-4 px-3 sm:px-6 flex flex-col items-center">
      {/* Compact sculpted yacht/boat glass vessel floating on top of the water meniscus */}
      <header
        ref={headerRef}
        style={{ willChange: 'transform' }}
        className="pointer-events-auto relative w-fit max-w-[calc(100vw-20px)]"
      >
        {/* Subtle yacht cabin/mast crown silhouette centered above the deck */}
        <div
          aria-hidden="true"
          className="pointer-events-none mx-auto w-24 sm:w-32 h-2.5 -mb-px rounded-t-full border-x border-t border-[var(--v-border)] bg-[var(--v-paper)]/85 backdrop-blur-md flex items-center justify-center gap-1.5"
        >
          <span className="w-1.5 h-1 rounded-full bg-[var(--v-pink)]/80" />
          <span className="w-6 h-0.5 rounded-full bg-[var(--v-blue)]/70" />
          <span className="w-1.5 h-1 rounded-full bg-[var(--v-blue)]/80" />
        </div>

        {/* Tapered yacht hull body: wide flat deck flaring slightly, curving into a sleek boat keel */}
        <div
          className="relative overflow-hidden liquid-surface border border-[var(--v-border)] shadow-[var(--v-shadow-soft)]"
          style={{
            borderRadius: '18px 26px 46px 38px / 14px 16px 36px 32px',
          }}
        >
          {/* Upper teak/glass deck rim highlight */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-4 top-0 h-px bg-gradient-to-r from-transparent via-white/75 dark:via-white/25 to-transparent"
          />

          <div className="px-5 sm:px-7 h-[52px] flex items-center justify-between gap-3 sm:gap-5">
            {/* Interactive ~nexi bow wordmark matching favicon emblem */}
            <a
              href="#"
              className="group inline-flex items-center gap-2 text-[var(--v-ink)] font-display font-bold tracking-tight transition-transform duration-200 hover:scale-[1.03] shrink-0"
              aria-label="NEXi home"
            >
              <svg
                viewBox="0 0 32 32"
                className="w-7 h-7 shrink-0 transition-transform duration-300 group-hover:scale-105 group-hover:rotate-[-4deg]"
                aria-hidden="true"
              >
                <rect width="32" height="32" rx="10" fill="var(--v-ink)" />
                <circle cx="12.5" cy="16" r="6.6" fill="#F0A4CC" fillOpacity="0.95" />
                <circle cx="19.5" cy="16" r="6.6" fill="#95BAE8" fillOpacity="0.9" />
                <path
                  d="M8.5 16.4C10.5 13.8 12.8 13.8 15.2 16.2C17.6 18.6 20 18.6 23.5 15.6"
                  fill="none"
                  stroke="var(--v-paper)"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                />
              </svg>
              <span className="text-base sm:text-lg leading-none">~nexi</span>
            </a>

            {/* Compact center deck rail */}
            <nav
              className="hidden md:flex items-center gap-0.5 rounded-full bg-[var(--v-beige)]/70 border border-[var(--v-border)] p-1"
              aria-label="Primary navigation"
              onMouseLeave={() => setHoveredId(null)}
            >
              {LINKS.map((link) => {
                const isHighlighted = currentHighlight === link.id;
                return (
                  <a
                    key={link.id}
                    href={link.href}
                    onMouseEnter={() => setHoveredId(link.id)}
                    onClick={() => setActiveId(link.id)}
                    className={cn(
                      'relative z-10 px-3.5 py-1 text-[13px] font-display font-medium rounded-full transition-colors duration-200 whitespace-nowrap',
                      isHighlighted
                        ? 'text-[var(--v-ink)]'
                        : 'text-[var(--v-text-2)] hover:text-[var(--v-ink)]'
                    )}
                  >
                    {isHighlighted && (
                      <motion.span
                        layoutId="nav-liquid-pill"
                        transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                        className="absolute inset-0 -z-10 rounded-full bg-[var(--v-paper)] border border-[var(--v-border)] shadow-sm"
                      />
                    )}
                    {link.label}
                  </a>
                );
              })}
            </nav>

            {/* Stern controls: SkyToggle + Mobile menu button */}
            <div className="flex items-center gap-2 shrink-0">
              <SkyToggle mode={mode} onModeChange={onModeChange} />

              <button
                type="button"
                onClick={toggleMenu}
                aria-expanded={mobileOpen}
                aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
                className="md:hidden p-2 rounded-full text-[var(--v-ink)] hover:bg-[var(--v-beige)] transition-colors cursor-pointer"
              >
                {mobileOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
              </button>
            </div>
          </div>

          {/* Sculpted hull keel waterline glow & scroll progress */}
          <div className="relative h-[3px] w-full bg-[var(--v-blue)]/25" aria-hidden="true">
            <div
              className="h-full origin-left bg-gradient-to-r from-[var(--v-pink)] via-[var(--v-blue)] to-[var(--v-pink)] transition-transform duration-150"
              style={{ transform: `scaleX(${Math.max(0.18, scrollProgress)})` }}
            />
          </div>
        </div>
      </header>

      {/* Mobile floating glass drawer */}
      <AnimatePresence>
        {mobileOpen && (
          <motion.div
            initial={{ opacity: 0, y: -10, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -10, scale: 0.98 }}
            transition={{ duration: 0.22, ease: [0.2, 0.8, 0.2, 1] }}
            className="pointer-events-auto md:hidden mt-2 w-full max-w-xs rounded-3xl liquid-surface border border-[var(--v-border)] bg-[var(--v-paper)]/95 p-3 shadow-xl"
          >
            <nav
              className="flex flex-col space-y-1 font-display text-base"
              role="navigation"
              aria-label="Mobile navigation"
            >
              {LINKS.map((link) => (
                <a
                  key={link.id}
                  href={link.href}
                  onClick={closeMenu}
                  className="px-4 py-3 rounded-2xl text-[var(--v-text)] hover:bg-[var(--v-beige)] transition-colors min-h-[44px] flex items-center justify-between"
                >
                  <span>{link.label}</span>
                  <ArrowRight className="w-4 h-4 opacity-45" />
                </a>
              ))}
            </nav>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default Navbar;
