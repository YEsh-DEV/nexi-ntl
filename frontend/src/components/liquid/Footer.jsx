import React, { useCallback } from 'react';
import { ExternalLink, HardDrive, Wifi, Activity } from 'lucide-react';

const scrollTo = (id) => {
  const el = document.getElementById(id);
  if (el) {
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
};

const NAV_LINKS = [
  { label: 'About', href: '#about' },
  { label: 'Sandbox', href: '#sandbox' },
  { label: 'Reviews', href: '#reviews' },
];

const ORDINANCE_LINKS = [
  'Academic Regulations 2024–25',
  'Hostel Residence Code',
  'Exam Cell Circulars',
  'Innovation & Seed Grants',
];

export const Footer = () => {
  const handleAnchor = useCallback(
    (e, id) => {
      e.preventDefault();
      scrollTo(id);
    },
    [scrollTo]
  );

  return (
    <footer
      className="border-t border-[var(--v-border)] bg-[var(--v-paper)]/60 backdrop-blur-sm"
      aria-label="Footer"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-8 lg:px-12 py-12 sm:py-16">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-16 mb-12">
          {/* Left: wordmark + note */}
          <div className="lg:col-span-5 space-y-4">
            <div className="flex items-center gap-2">
              <span className="font-mono text-xs font-medium text-[var(--v-text-2)]">~n</span>
              <span className="font-display font-bold text-[var(--v-text)] tracking-tight text-xl">
                nexi
              </span>
            </div>
            <p className="font-mono text-[var(--v-text-2)] text-xs leading-relaxed max-w-xs">
              SRM University-AP &bull; Mangalagiri, Amaravati
            </p>
            <p className="text-sm text-[var(--v-text-2)] leading-relaxed max-w-xs">
              Real-time Dual-RAG &amp; LiveKit Campus Voice interface for verified university policies.
            </p>
          </div>

          {/* Navigation column */}
          <div className="lg:col-span-3 space-y-2">
            <h4 className="font-mono text-[var(--v-text)] text-xs uppercase tracking-wider font-semibold mb-2">
              Navigation
            </h4>
            {NAV_LINKS.map((link) => (
              <button
                key={link.label}
                type="button"
                onClick={(e) => handleAnchor(e, link.href.replace('#', ''))}
                className="w-full text-left py-1.5 text-xs font-display text-[var(--v-text-2)] hover:text-[var(--v-text)] hover:underline transition-colors"
              >
                {link.label}
              </button>
            ))}
          </div>

          {/* Ordinance Index column */}
          <div className="lg:col-span-4 space-y-2">
            <h4 className="font-mono text-[var(--v-text)] text-xs uppercase tracking-wider font-semibold mb-2">
              Ordinance Index
            </h4>
            {ORDINANCE_LINKS.map((label) => (
              <button
                key={label}
                type="button"
                onClick={(e) => handleAnchor(e, 'sandbox')}
                className="w-full text-left py-1.5 text-xs font-display text-[var(--v-text-2)] hover:text-[var(--v-text)] hover:underline transition-colors"
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Bottom strip */}
        <div className="pt-8 border-t border-[var(--v-border)] flex flex-col sm:flex-row items-center justify-between text-xs font-mono gap-3 sm:gap-6">
          <p className="text-[var(--v-text-2)] leading-none">
            NEXi Campus Intelligence &bull; Pure React + Vite SPA
          </p>
          <div className="flex items-center gap-2 text-[var(--v-text-2)] leading-none">
            <HardDrive className="w-3 h-3 shrink-0" aria-hidden="true" />
            <span>Grounded</span>
            <span className="h-3 px-0.5">•</span>
            <Wifi className="w-3 h-3 shrink-0" aria-hidden="true" />
            <span>Dual-RAG Hybrid</span>
            <span className="h-3 px-0.5">•</span>
            <Activity className="w-3 h-3 shrink-0" aria-hidden="true" />
            <span>EN / TE / HI</span>
          </div>
          <div className="flex items-center gap-2 text-[var(--v-text-2)] leading-none">
            <a
              href="https://github.com/YEsh-DEV/nexi-ntl"
              target="_blank"
              rel="noopener noreferrer"
              className="text-[var(--v-text-2)] hover:text-[var(--v-text)] hover:underline transition-colors"
            >
              GitHub
            </a>
            <a
              href="https://srmap.edu.in"
              target="_blank"
              rel="noopener noreferrer"
              className="text-[var(--v-text-2)] hover:text-[var(--v-text)] hover:underline transition-colors inline-flex items-center gap-1"
            >
              srmap.edu.in <ExternalLink className="w-3 h-3 shrink-0" />
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
};
