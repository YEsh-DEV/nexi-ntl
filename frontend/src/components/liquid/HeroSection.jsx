import React, { useCallback, useRef } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { ArrowRight, Mic } from 'lucide-react';
import { TextReveal, VariableProximity } from '../prompt-bond/text';

gsap.registerPlugin(useGSAP, ScrollTrigger);

const STATS = [
  { value: '817', label: 'Ordinance Chunks', glow: 'hover:border-[var(--v-pink)] hover:bg-[var(--v-pink)]/12' },
  { value: '98.4%', label: 'Grounded Precision', glow: 'hover:border-[var(--v-blue)] hover:bg-[var(--v-blue)]/12' },
  { value: 'EN • తెలుగు • हिन्दी', label: 'Multilingual Voice', glow: 'hover:border-[var(--v-olive)] hover:bg-[var(--v-olive)]/12', smallText: true },
  { value: '<1.1s', label: 'P95 Response', glow: 'hover:border-[var(--v-yellow)] hover:bg-[var(--v-yellow)]/15' },
];

export const HeroSection = ({ onStartVoice }) => {
  const heroRef = useRef(null);

  const handleStartVoice = useCallback(() => {
    onStartVoice?.();
    const target = document.getElementById('sandbox');
    if (target) {
      if (window.__nexiLenis) {
        window.__nexiLenis.scrollTo(target, { offset: -76, duration: 1.05 });
      } else {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }
  }, [onStartVoice]);

  useGSAP(
    () => {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

      gsap.from('.hero-anim', {
        y: 24,
        opacity: 0,
        duration: 0.75,
        stagger: 0.11,
        ease: 'power3.out',
        clearProps: 'transform',
      });

      gsap.to('.hero-scrub-layer', {
        y: -36,
        ease: 'none',
        scrollTrigger: {
          trigger: heroRef.current,
          start: 'top top',
          end: 'bottom top',
          scrub: true,
        },
      });
    },
    { scope: heroRef }
  );

  return (
    <section
      id="hero"
      ref={heroRef}
      className="relative min-h-[86vh] sm:min-h-[92vh] flex items-center justify-center pt-24 pb-16 sm:pt-28 sm:pb-24 overflow-hidden select-none"
    >
      {/* Moving ambient radial washes */}
      <div className="absolute inset-0 z-0 overflow-hidden pointer-events-none">
        <div
          className="animate-liquid-drift absolute top-[-10%] left-[-6%] w-[46vw] h-[46vw] rounded-full bg-[var(--v-pink)] opacity-[0.16] blur-[120px]"
          aria-hidden="true"
        />
        <div
          className="animate-liquid-drift absolute bottom-[-12%] right-[-6%] w-[50vw] h-[50vw] rounded-full bg-[var(--v-blue)] opacity-[0.16] blur-[120px]"
          style={{ animationDelay: '-7s' }}
          aria-hidden="true"
        />
      </div>

      {/* Foreground copy left half + open right aquatic showcase */}
      <div className="hero-scrub-layer relative z-10 w-full max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pointer-events-none">
        <div className="grid grid-cols-1 lg:grid-cols-12 items-center gap-8 lg:gap-10">
          <div className="lg:col-span-7 text-left">
            {/* Interactive variable-weight headline */}
            <h1 className="hero-anim font-display font-bold tracking-tight text-[clamp(2.4rem,5.4vw,4.7rem)] leading-[1.03] text-[var(--v-ink)] pointer-events-none">
              <VariableProximity
                text="Campus answers,"
                radius={230}
                fromWeight={580}
                toWeight={800}
                className="block text-left text-[var(--v-ink)] pointer-events-auto"
              />
              <VariableProximity
                text="grounded & alive."
                radius={230}
                fromWeight={440}
                toWeight={800}
                className="block mt-1 sm:mt-2 text-left text-[var(--v-brand)] pointer-events-auto"
              />
            </h1>

            {/* Subtitle */}
            <div className="hero-anim">
              <TextReveal
                as="p"
                text="NEXi is SRM University-AP's real-time multilingual voice and Dual-RAG campus assistant. Query 817 indexed ordinances in English, తెలుగు, and हिन्दी with clause-locked citations and zero hallucination."
                className="mt-5 sm:mt-7 max-w-xl text-base sm:text-lg leading-relaxed text-[var(--v-text-2)] pointer-events-auto"
              />
            </div>

            {/* Interactive liquid hover CTAs */}
            <div className="hero-anim flex flex-wrap items-center justify-start gap-3 sm:gap-4 mt-8 sm:mt-10 pointer-events-auto">
              <a
                href="#sandbox"
                className="group inline-flex items-center gap-2 px-7 py-3.5 rounded-full bg-[var(--v-pink)] text-[var(--v-on-accent)] font-display font-semibold text-sm sm:text-base shadow-sm transition-all duration-300 hover:shadow-[0_10px_28px_rgba(240,164,204,0.45)] hover:-translate-y-0.5 active:translate-y-0"
              >
                <span>Open Live Sandbox</span>
                <ArrowRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
              </a>
              <button
                type="button"
                onClick={handleStartVoice}
                className="group inline-flex items-center gap-2 px-7 py-3.5 rounded-full border border-[var(--v-border)] bg-[var(--v-paper)]/90 text-[var(--v-text)] font-display font-semibold text-sm sm:text-base transition-all duration-300 hover:border-[var(--v-blue)] hover:bg-[var(--v-beige)] hover:-translate-y-0.5 cursor-pointer"
                aria-label="Start a live voice call"
              >
                <Mic className="w-4 h-4 text-[var(--v-blue-deep)] transition-transform duration-200 group-hover:scale-110" />
                <span>Start Voice Call</span>
              </button>
            </div>

            {/* Interactive hover-reactive telemetry dock */}
            <div className="hero-anim mt-10 sm:mt-12 max-w-xl liquid-surface rounded-[24px] p-2 pointer-events-auto">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-center">
                {STATS.map((stat) => (
                  <div
                    key={stat.label}
                    className={`rounded-[18px] border border-transparent px-2.5 py-3 transition-all duration-300 hover:-translate-y-0.5 ${stat.glow}`}
                  >
                    <div
                      className={`text-[var(--v-ink)] font-display font-bold ${
                        stat.smallText ? 'text-xs sm:text-sm' : 'text-base sm:text-lg'
                      }`}
                    >
                      {stat.value}
                    </div>
                    <div className="mt-0.5 text-[var(--v-text-2)] text-[10px] font-mono uppercase tracking-wider">
                      {stat.label}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Open underwater right-half stage reserved for living organisms */}
          <div className="hidden lg:block lg:col-span-5 min-h-[420px]" aria-hidden="true" />
        </div>
      </div>
    </section>
  );
};

export default HeroSection;
