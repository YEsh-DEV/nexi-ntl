import React, { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { motion } from 'motion/react';
import { Check, Copy, ExternalLink, Mail } from 'lucide-react';
import { VariableProximity } from '../prompt-bond/text';
import { cn } from '../prompt-bond/controls';

gsap.registerPlugin(useGSAP, ScrollTrigger);

const LIQUID_STICKERS = [
  {
    id: 'sec',
    label: 'Sec 4.2',
    sub: 'ATTENDANCE',
    bg: 'bg-[var(--v-pink)]',
    shape: 'rounded-full px-4 py-2',
    pos: 'left-[2%] sm:left-[7%] top-[56%]',
    rotate: -10,
  },
  {
    id: 'chunks',
    label: '817',
    sub: 'CHUNKS',
    bg: 'bg-[var(--v-olive)]',
    shape: 'rounded-[18px] px-3.5 py-2',
    pos: 'left-[14%] sm:left-[20%] -bottom-4 sm:bottom-2',
    rotate: 8,
  },
  {
    id: 'voice',
    label: 'EN·TE·HI',
    sub: 'VOICE',
    bg: 'bg-[var(--v-yellow)]',
    shape: 'rounded-full px-3.5 py-1.5',
    pos: 'right-[12%] sm:right-[18%] -top-4 sm:top-4',
    rotate: 7,
  },
  {
    id: 'orb',
    label: '~nexi',
    sub: 'DUAL-RAG',
    bg: 'bg-[var(--v-blue)]',
    shape: 'rounded-[20px] px-4 py-2',
    pos: 'right-[2%] sm:right-[7%] top-[58%]',
    rotate: -7,
  },
];

const FAREWELL_WORDS = ['ask ~nexi!', 'see ya!', 'say hello!', 'stay curious!'];

const FOOTER_LINKS = [
  { label: 'Overview', href: '#about' },
  { label: 'Live Sandbox', href: '#sandbox' },
  { label: 'Peer Reviews', href: '#reviews' },
];

export const Footer = () => {
  const footerRef = useRef(null);
  const scriptWordRef = useRef(null);
  const underlinePathRef = useRef(null);
  const [wordIndex, setWordIndex] = useState(0);
  const [writeTrigger, setWriteTrigger] = useState(0);
  const [copied, setCopied] = useState(false);

  const email = 'campus-ai@nexi-srmap.edu';

  const replayScriptWrite = (isScroll = false) => {
    if (typeof window === 'undefined') return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    if (scriptWordRef.current) {
      gsap.fromTo(
        scriptWordRef.current,
        { clipPath: 'inset(0 100% 0 0)', opacity: 0.4, scale: isScroll ? 0.98 : 0.94 },
        {
          clipPath: 'inset(0 0% 0 0)',
          opacity: 1,
          scale: 1,
          duration: 0.92,
          ease: 'power2.out',
        }
      );
    }

    if (underlinePathRef.current) {
      const len = underlinePathRef.current.getTotalLength?.() || 560;
      gsap.fromTo(
        underlinePathRef.current,
        { strokeDasharray: len, strokeDashoffset: len },
        {
          strokeDashoffset: 0,
          duration: 0.85,
          delay: 0.16,
          ease: 'power2.inOut',
        }
      );
    }
  };

  useGSAP(
    () => {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

      gsap.from('.footer-reveal', {
        y: 26,
        opacity: 0,
        duration: 0.75,
        stagger: 0.1,
        ease: 'power3.out',
        clearProps: 'transform',
        scrollTrigger: {
          trigger: footerRef.current,
          start: 'top 84%',
          once: true,
        },
      });

      gsap.from('.footer-sticker', {
        scale: 0.55,
        opacity: 0,
        y: 20,
        duration: 0.65,
        stagger: 0.09,
        ease: 'back.out(1.7)',
        clearProps: 'opacity',
        scrollTrigger: {
          trigger: '.footer-stage',
          start: 'top 82%',
          once: true,
        },
      });

      ScrollTrigger.create({
        trigger: '.footer-stage',
        start: 'top 82%',
        once: true,
        onEnter: () => replayScriptWrite(true),
      });
    },
    { scope: footerRef }
  );

  // Re-trigger handwriting animation whenever user taps to cycle the cursive word
  useEffect(() => {
    if (writeTrigger === 0) return;
    replayScriptWrite(false);

    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches && footerRef.current) {
      const stickers = footerRef.current.querySelectorAll('.footer-sticker');
      if (stickers.length) {
        gsap.fromTo(
          stickers,
          { y: -6 },
          { y: 0, duration: 0.45, stagger: 0.04, ease: 'back.out(2.2)', overwrite: 'auto' }
        );
      }
    }
  }, [writeTrigger]);

  const handleCycleWord = () => {
    setWordIndex((prev) => (prev + 1) % FAREWELL_WORDS.length);
    setWriteTrigger((c) => c + 1);
  };

  const handleCopyEmail = async () => {
    try {
      await navigator.clipboard.writeText(email);
    } catch {
      // Clipboard may be restricted in headless contexts
    }
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <footer
      ref={footerRef}
      aria-label="Footer"
      className="relative overflow-x-clip pb-16 sm:pb-20"
    >
      {/* Sculpted arched wave shoreline divider separating watered Reviews from dry Footer */}
      <div
        aria-hidden="true"
        className="pointer-events-none relative z-[2] -mt-20 sm:-mt-28 w-full h-20 sm:h-28 overflow-hidden"
      >
        <svg
          viewBox="0 0 1440 120"
          preserveAspectRatio="none"
          className="block w-full h-full"
          xmlns="http://www.w3.org/2000/svg"
        >
          <defs>
            <linearGradient id="nexi_shore_arch_stroke" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="var(--v-pink)" stopOpacity="0.65" />
              <stop offset="50%" stopColor="var(--v-blue)" stopOpacity="0.78" />
              <stop offset="100%" stopColor="var(--v-pink)" stopOpacity="0.65" />
            </linearGradient>
          </defs>
          {/* Soft upper liquid swell lapping behind the arch */}
          <path
            d="M0,74 Q360,12 720,44 T1440,68 L1440,120 L0,120 Z"
            fill="var(--v-blue)"
            fillOpacity="0.16"
          />
          <path
            d="M0,84 Q420,26 780,58 T1440,76 L1440,120 L0,120 Z"
            fill="var(--v-pink)"
            fillOpacity="0.14"
          />
          {/* Dry footer island arch base (canvas + warm shore tint) */}
          <path
            d="M0,96 Q720,4 1440,96 L1440,120 L0,120 Z"
            fill="var(--v-canvas)"
          />
          <path
            d="M0,96 Q720,4 1440,96 L1440,120 L0,120 Z"
            className="fill-[var(--v-beige)]/45 dark:fill-[var(--v-paper)]/60"
          />
          {/* Crisp pastel shoreline arch rim */}
          <path
            d="M0,96 Q720,4 1440,96"
            fill="none"
            stroke="url(#nexi_shore_arch_stroke)"
            strokeWidth="2.4"
            strokeLinecap="round"
          />
        </svg>
      </div>

      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-0 bg-[var(--v-canvas)]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-0 bg-[var(--v-beige)]/45 dark:bg-[var(--v-paper)]/60"
      />

      <div className="relative z-10 max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 pt-10 sm:pt-14">
        {/* Centered Sticker & Cursive Writing Stage */}
        <div className="footer-stage relative mx-auto max-w-4xl py-10 sm:py-14 text-center">
          {/* Playful Pink / Blue / Olive / Yellow Liquid Badges */}
          {LIQUID_STICKERS.map((s) => (
            <div
              key={s.id}
              className={cn(
                'footer-sticker hidden md:inline-flex flex-col items-center justify-center absolute z-20 select-none border-2 border-[var(--v-paper)] shadow-[0_8px_22px_rgba(38,40,45,0.14)] text-[var(--v-on-accent)] transition-transform duration-300 hover:scale-110 hover:rotate-0',
                s.bg,
                s.shape,
                s.pos
              )}
              style={{ transform: `rotate(${s.rotate}deg)` }}
            >
              <span className="font-display font-extrabold text-sm leading-none tracking-tight">
                {s.label}
              </span>
              <span className="font-mono text-[8px] font-bold tracking-[0.14em] opacity-80 mt-0.5">
                {s.sub}
              </span>
            </div>
          ))}

          <h2 className="footer-reveal inline-flex flex-wrap items-center justify-center gap-x-3 sm:gap-x-4 gap-y-3 font-display font-bold tracking-tight text-[clamp(2.3rem,6vw,4.6rem)] leading-none text-[var(--v-ink)]">
            <VariableProximity
              text="Stay grounded,"
              radius={190}
              fromWeight={580}
              toWeight={800}
              className="!inline-block !w-auto"
            />
            <motion.button
              type="button"
              onClick={handleCycleWord}
              whileTap={{ scale: 0.96 }}
              title="Tap to change phrase"
              aria-label={`Interactive cursive word: ${FAREWELL_WORDS[wordIndex]}. Tap to change.`}
              className="group relative inline-flex items-center cursor-pointer bg-transparent border-0 p-0 focus:outline-none"
            >
              <span
                ref={scriptWordRef}
                style={{ fontFamily: "'Caveat', cursive", display: 'inline-block' }}
                className="text-[clamp(2.8rem,7vw,5.4rem)] leading-[0.95] font-bold text-[var(--v-brand)] dark:text-[var(--v-pink)] pr-1.5 transition-colors duration-200 group-hover:text-[var(--v-pink)]"
              >
                {FAREWELL_WORDS[wordIndex]}
              </span>
              <svg
                viewBox="0 0 260 28"
                fill="none"
                className="pointer-events-none absolute -bottom-2 left-0 w-full h-5 overflow-visible"
                aria-hidden="true"
              >
                <path
                  ref={underlinePathRef}
                  d="M4 18 C 58 6, 132 24, 254 9"
                  stroke="var(--v-pink)"
                  strokeWidth="5"
                  strokeLinecap="round"
                />
              </svg>
            </motion.button>
          </h2>

          <p className="footer-reveal mt-7 text-sm sm:text-base text-[var(--v-text-2)] max-w-md mx-auto leading-relaxed">
            Built for SRM University-AP, Amaravati.
            <br />
            Verified Dual-RAG retrieval &amp; EN / తెలుగు / हिन्दी WebRTC voice.
          </p>

          {/* Compact mobile badge strip on smaller viewports */}
          <div className="footer-reveal mt-6 flex md:hidden flex-wrap items-center justify-center gap-2">
            {LIQUID_STICKERS.map((s) => (
              <span
                key={s.id}
                className={cn(
                  'inline-flex items-center gap-1.5 rounded-full border border-[var(--v-paper)] px-3 py-1 text-[11px] font-display font-bold text-[var(--v-on-accent)] shadow-sm',
                  s.bg
                )}
              >
                <span>{s.label}</span>
                <span className="font-mono text-[9px] opacity-75">{s.sub}</span>
              </span>
            ))}
          </div>
        </div>

        {/* Center Action Pill + Quick Links Bar */}
        <div className="footer-reveal mt-6 sm:mt-8 flex flex-col md:flex-row items-center justify-center gap-4 sm:gap-6">
          <button
            type="button"
            onClick={handleCopyEmail}
            className="group max-w-full inline-flex items-center gap-2 sm:gap-3 rounded-full border border-[var(--v-border)] bg-[var(--v-paper)] pl-1.5 pr-3 sm:pl-2 sm:pr-4 py-1.5 shadow-sm transition-all duration-200 hover:border-[var(--v-pink)] hover:-translate-y-0.5 cursor-pointer"
            aria-label="Copy campus assistant address"
          >
            <span className="w-7 h-7 sm:w-8 sm:h-8 rounded-full bg-[var(--v-pink)] text-[var(--v-on-accent)] flex items-center justify-center shrink-0 transition-transform duration-200 group-hover:scale-105">
              {copied ? <Check className="w-3.5 h-3.5 sm:w-4 sm:h-4" /> : <Mail className="w-3.5 h-3.5 sm:w-4 sm:h-4" />}
            </span>
            <span className="font-mono text-[11px] sm:text-sm text-[var(--v-ink)] whitespace-nowrap">
              {email}
            </span>
            <span className="inline-flex items-center gap-1 rounded-full bg-[var(--v-beige)] px-2 sm:px-2.5 py-0.5 font-mono text-[9px] sm:text-[10px] uppercase tracking-wider text-[var(--v-text-2)] shrink-0">
              <Copy className="w-2.5 h-2.5" />
              {copied ? 'Copied' : 'Copy'}
            </span>
          </button>

          <nav className="flex flex-wrap items-center justify-center gap-4 sm:gap-6 text-xs sm:text-sm font-display font-medium text-[var(--v-text-2)]">
            {FOOTER_LINKS.map((link) => (
              <a
                key={link.label}
                href={link.href}
                className="hover:text-[var(--v-ink)] transition-colors hover:underline underline-offset-4"
              >
                {link.label}
              </a>
            ))}
            <a
              href="https://github.com/YEsh-DEV/nexi-ntl"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-[var(--v-ink)] transition-colors hover:underline underline-offset-4"
            >
              GitHub
            </a>
            <a
              href="https://srmap.edu.in"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 hover:text-[var(--v-ink)] transition-colors hover:underline underline-offset-4"
            >
              srmap.edu.in
              <ExternalLink className="w-3 h-3 opacity-70" />
            </a>
          </nav>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
