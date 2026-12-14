import React from 'react';
import { CheckCircle2, ShieldCheck } from 'lucide-react';
import { CursorOrganisms } from './CursorOrganisms';
import { Marquee } from './Marquee';
import { VariableProximity } from '../prompt-bond/text';
import { cn } from '../prompt-bond/controls';

const CREATURES = [
  { tone: 0, radius: 26, x: 0.06, y: 0.28, follow: 0.5, orbit: 44, speed: 1.0, phase: 0.0, eyes: false },
  { tone: 2, radius: 24, x: 0.94, y: 0.30, follow: 0.5, orbit: 44, speed: 0.95, phase: 2.2, eyes: false },
  { tone: 0, radius: 20, x: 0.07, y: 0.72, follow: 0.45, orbit: 40, speed: 1.1, phase: 4.4, eyes: false },
  { tone: 2, radius: 22, x: 0.93, y: 0.68, follow: 0.45, orbit: 42, speed: 1.05, phase: 1.6, eyes: false },
];

const TONE_CLASS = {
  0: 'bg-[var(--v-pink)] text-[var(--v-on-accent)]',   // pink
  1: 'bg-[var(--v-blue)] text-[var(--v-on-accent)]',   // blue
  2: 'bg-[var(--v-olive)] text-[var(--v-on-accent)]',  // olive
  3: 'bg-[var(--v-yellow)] text-[var(--v-on-accent)]', // yellow
};

const REVIEWS = [
  {
    id: 1,
    name: 'Rohan Sharma',
    dept: 'CSE III Year',
    tone: 0,
    badge: 'Sec 4.2 Attendance',
    quote: 'NEXi gave me the exact attendance condonation section from the 2024 academic ordinances in under two seconds — no waiting at the student affairs desk.',
  },
  {
    id: 2,
    name: 'Pooja Reddy',
    dept: 'ECE II Year',
    tone: 1,
    badge: 'Hostel Clause 8.1',
    quote: 'మా అమ్మగారు హాస్టల్ ఫీజు మరియు కర్ఫ్యూ సమయాల గురించి తెలుగులో మాట్లాడారు. నెక్సీ స్పష్టమైన తెలుగులో వివరించింది.',
  },
  {
    id: 3,
    name: 'Aditya Verma',
    dept: 'MBA I Year',
    tone: 2,
    badge: 'CoE Exam Hall',
    quote: 'Zero hallucination is what sets NEXi apart. It quoted the Directorate of Research guidelines word-for-word rather than guessing.',
  },
  {
    id: 4,
    name: 'Siva Karthik',
    dept: 'M.Tech AI Scholar',
    tone: 3,
    badge: 'R&D Seed Grant',
    quote: 'The seed grant application process was explained with the exact IRIS portal steps and faculty mentor requirements.',
  },
  {
    id: 5,
    name: 'Meera Thomas',
    dept: 'Mech IV Year',
    tone: 0,
    badge: 'Library Hours',
    quote: 'During end-sems, I could check library timings and exam hall rules instantly in Hindi. Dialect-aware and crystal clear.',
  },
  {
    id: 6,
    name: 'Aanya Nair',
    dept: 'Biotech II Year',
    tone: 1,
    badge: 'Medical Condonation',
    quote: 'My medical condonation query was resolved with the precise Dean approval clause and the three-working-day proof window.',
  },
];

const MONOGRAMS = {
  'Rohan Sharma': 'RS',
  'Pooja Reddy': 'PR',
  'Aditya Verma': 'AV',
  'Siva Karthik': 'SK',
  'Meera Thomas': 'MT',
  'Aanya Nair': 'AN',
};

export function ReviewsSection() {
  return (
    <section id="reviews" className="scroll-mt-20 py-12 sm:py-28 px-4 sm:px-8 lg:px-12 max-w-7xl mx-auto bg-[var(--v-canvas)]">
      {/* Subtle corner cursor organisms framing the header */}
      <div className="pointer-events-none absolute inset-0 z-0">
        <CursorOrganisms
          followStrength={0.75}
          contour={0.45}
          creatures={CREATURES}
          className="inset-0"
        />
      </div>

      <div className="relative z-10 max-w-5xl mx-auto">
        <div className="mb-10">
          <p className="font-mono text-xs uppercase tracking-[0.2em] text-[var(--v-text-2)] mb-3">
            Peer Verification &bull; SRM University-AP
          </p>
          <VariableProximity
            text="Trusted across campus departments."
            radius={160}
            fromWeight={400}
            toWeight={850}
            className="font-display text-[var(--v-text)] text-4xl sm:text-5xl lg:text-6xl leading-tight mb-4"
          />
          <p className="text-sm sm:text-base text-[var(--v-text-2)] max-w-xl leading-relaxed">
            Verified student peers across CSE, ECE, MBA, M.Tech AI, Mechanical, and Biotech departments confirm NEXi&rsquo;s grounded, multilingual policy responses.
          </p>
        </div>

        {/* Dual-row infinite smooth marquee */}
        <div className="relative mb-16 overflow-hidden">
          <div className="absolute inset-x-0 top-0 h-2 bg-gradient-to-b from-[var(--v-canvas)] via-transparent to-[var(--v-canvas)] pointer-events-none" />
          <div className="absolute inset-x-0 bottom-0 h-2 bg-gradient-to-t from-[var(--v-canvas)] via-transparent to-[var(--v-canvas)] pointer-events-none" />

          <Marquee pauseOnHover className="pb-4">
            {REVIEWS.map((r) => (
              <span key={r.id} className="whitespace-nowrap px-4 py-1.5 rounded-full border border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text-2)] text-xs font-display">
                {r.name} &middot; {r.dept}
              </span>
            ))}
          </Marquee>
          <Marquee pauseOnHover reverse={true} className="pb-4">
            {REVIEWS.map((r) => (
              <span key={r.id} className="whitespace-nowrap px-4 py-1.5 rounded-full border border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text-2)] text-xs font-display">
                Verified &bull; {r.badge}
              </span>
            ))}
          </Marquee>
        </div>

        {/* Review cards grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-6">
          {REVIEWS.map((r) => (
            <div
              key={r.id}
              className="liquid-card p-6 sm:p-8 rounded-[20px] flex flex-col hover:border-[var(--v-border-strong)] transition-all"
            >
              <div className="flex items-center justify-between mb-5">
                <div
                  className={cn(
                    'flex items-center justify-center w-9 h-9 rounded-full shrink-0 font-mono font-bold text-[11px]',
                    TONE_CLASS[r.tone]
                  )}
                >
                  {MONOGRAMS[r.name]}
                </div>
                <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--v-text-2)] bg-[var(--v-beige)]/60 px-2 py-0.5 rounded-full">
                  Verified
                </span>
              </div>

              <p className="text-[var(--v-text)] font-display text-sm sm:text-base leading-relaxed italic mb-6">
                "{r.quote}"
              </p>

              <div className="pt-4 border-t border-[var(--v-border)] flex items-center space-x-3">
                <div className={cn('h-8 w-8 rounded-full shrink-0 flex items-center justify-center font-mono font-bold text-[11px]', TONE_CLASS[r.tone])}>
                  {MONOGRAMS[r.name]}
                </div>
                <div className="overflow-hidden">
                  <div className="flex items-center space-x-1.5">
                    <span className="font-display font-semibold text-[var(--v-text)] text-sm truncate">
                      {r.name}
                    </span>
                    <CheckCircle2 className="w-3 h-3 text-[var(--v-blue)] shrink-0" />
                  </div>
                  <div className="text-[10px] text-[var(--v-text-2)] font-mono truncate">{r.dept}</div>
                </div>
              </div>

              <div className="mt-4">
                <ShieldCheck className="w-3 h-3 text-[var(--v-blue)] shrink-0" />
                <span className="ml-1.5 text-[10px] font-mono font-semibold text-[var(--v-text-2)] uppercase tracking-[0.12em]">
                  {r.badge}
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
