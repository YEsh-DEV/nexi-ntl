import React, { useRef } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { CheckCircle2, ShieldCheck } from 'lucide-react';
import { Marquee } from './Marquee';
import { VariableProximity } from '../prompt-bond/text';
import { cn } from '../prompt-bond/controls';

gsap.registerPlugin(useGSAP, ScrollTrigger);

const TONE_CLASS = {
  0: 'bg-[var(--v-pink)] text-[var(--v-on-accent)]',
  1: 'bg-[var(--v-blue)] text-[var(--v-on-accent)]',
  2: 'bg-[var(--v-olive)] text-[var(--v-on-accent)]',
  3: 'bg-[var(--v-yellow)] text-[var(--v-on-accent)]',
};

const REVIEWS = [
  {
    id: 1,
    name: 'Rohan Sharma',
    initials: 'RS',
    dept: 'CSE III Year',
    tone: 0,
    badge: 'Sec 4.2 Attendance',
    quote:
      'NEXi gave me the exact attendance condonation section from the 2024 academic ordinances in under two seconds — no waiting at the student affairs desk.',
  },
  {
    id: 2,
    name: 'Pooja Reddy',
    initials: 'PR',
    dept: 'ECE II Year',
    tone: 1,
    badge: 'Hostel Clause 8.1',
    quote:
      'మా అమ్మగారు హాస్టల్ ఫీజు మరియు కర్ఫ్యూ సమయాల గురించి తెలుగులో మాట్లాడారు. నెక్సీ స్పష్టమైన తెలుగులో వివరించింది.',
  },
  {
    id: 3,
    name: 'Aditya Verma',
    initials: 'AV',
    dept: 'MBA I Year',
    tone: 2,
    badge: 'CoE Exam Hall',
    quote:
      'Zero hallucination is what sets NEXi apart. It quoted the Controller of Examinations guidelines word-for-word rather than guessing.',
  },
  {
    id: 4,
    name: 'Siva Karthik',
    initials: 'SK',
    dept: 'M.Tech AI Scholar',
    tone: 3,
    badge: 'R&D Seed Grant',
    quote:
      'The seed grant application process was explained with the exact IRIS portal steps and faculty mentor endorsement norms.',
  },
  {
    id: 5,
    name: 'Meera Thomas',
    initials: 'MT',
    dept: 'Mech IV Year',
    tone: 0,
    badge: 'Library Hours',
    quote:
      'During end-sems, I could check reading hall timings and ID rules instantly in Hindi. Conversational, calm, and always cited.',
  },
  {
    id: 6,
    name: 'Aanya Nair',
    initials: 'AN',
    dept: 'Biotech II Year',
    tone: 1,
    badge: 'Medical Condonation',
    quote:
      'My medical condonation question returned the exact Dean approval threshold and the three-working-day submission window.',
  },
];

function ReviewCard({ review }) {
  return (
    <article className="group liquid-card w-[320px] sm:w-[350px] shrink-0 p-6 rounded-[22px] flex flex-col justify-between transition-all duration-300 hover:-translate-y-1.5 hover:border-[var(--v-pink)]/60">
      <div>
        <div className="flex items-center justify-between gap-2 mb-4">
          <span className="inline-flex items-center gap-1.5 text-[10px] font-mono font-semibold text-[var(--v-ink)] bg-[var(--v-beige)] px-2.5 py-1 rounded-full uppercase tracking-wider transition-colors group-hover:bg-[var(--v-pink)]/25">
            <ShieldCheck className="w-3 h-3 text-[var(--v-blue-deep)] shrink-0" />
            {review.badge}
          </span>
          <span className="text-[10px] font-mono uppercase tracking-wider text-[var(--v-text-2)]">
            Verified
          </span>
        </div>

        <p className="text-[var(--v-text)] text-sm leading-relaxed mb-6">
          “{review.quote}”
        </p>
      </div>

      <div className="pt-4 border-t border-[var(--v-border)] flex items-center gap-3">
        <div
          className={cn(
            'h-9 w-9 rounded-full shrink-0 flex items-center justify-center font-mono font-bold text-xs transition-transform duration-300 group-hover:scale-110',
            TONE_CLASS[review.tone]
          )}
        >
          {review.initials}
        </div>
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="font-display font-semibold text-[var(--v-ink)] text-sm truncate">
              {review.name}
            </span>
            <CheckCircle2 className="w-3.5 h-3.5 text-[var(--v-blue-deep)] shrink-0" />
          </div>
          <div className="text-[11px] text-[var(--v-text-2)] font-mono truncate">
            {review.dept}
          </div>
        </div>
      </div>
    </article>
  );
}

export function ReviewsSection() {
  const sectionRef = useRef(null);
  const firstRow = REVIEWS.slice(0, 3);
  const secondRow = REVIEWS.slice(3, 6);

  useGSAP(
    () => {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

      gsap.from('.reviews-header', {
        y: 26,
        opacity: 0,
        duration: 0.7,
        ease: 'power3.out',
        clearProps: 'transform',
        scrollTrigger: {
          trigger: sectionRef.current,
          start: 'top 82%',
          once: true,
        },
      });

      gsap.from('.reviews-row-one', {
        x: -28,
        opacity: 0,
        duration: 0.75,
        ease: 'power3.out',
        clearProps: 'transform',
        scrollTrigger: {
          trigger: '.reviews-marquee-wrap',
          start: 'top 85%',
          once: true,
        },
      });

      gsap.from('.reviews-row-two', {
        x: 28,
        opacity: 0,
        duration: 0.75,
        delay: 0.1,
        ease: 'power3.out',
        clearProps: 'transform',
        scrollTrigger: {
          trigger: '.reviews-marquee-wrap',
          start: 'top 85%',
          once: true,
        },
      });
    },
    { scope: sectionRef }
  );

  return (
    <section
      id="reviews"
      ref={sectionRef}
      className="relative z-10 scroll-mt-20 pt-16 sm:pt-24 pb-28 sm:pb-36 overflow-hidden"
    >
      <div className="relative z-10 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="reviews-header mb-12 max-w-2xl">
          <h2 className="font-display font-bold text-3xl sm:text-5xl text-[var(--v-ink)] tracking-tight leading-[1.08] mb-4 text-left">
            <VariableProximity
              text="Trusted across campus departments."
              radius={200}
              fromWeight={560}
              toWeight={800}
              className="block text-left"
            />
          </h2>
          <p className="text-base text-[var(--v-text-2)] leading-relaxed">
            Students and research scholars across CSE, ECE, MBA, and M.Tech AI rely on NEXi for
            instant, clause-accurate policy answers.
          </p>
        </div>

        {/* Dual-row opposite Marquee cards faded cleanly via mask so ocean tint stays seamless */}
        <div
          className="reviews-marquee-wrap relative overflow-hidden"
          style={{
            WebkitMaskImage:
              'linear-gradient(to right, transparent 0%, black 6%, black 94%, transparent 100%)',
            maskImage:
              'linear-gradient(to right, transparent 0%, black 6%, black 94%, transparent 100%)',
          }}
        >

          <div className="reviews-row-one">
            <Marquee pauseOnHover className="py-2 [--duration:42s]">
              {firstRow.map((r) => (
                <ReviewCard key={r.id} review={r} />
              ))}
            </Marquee>
          </div>
          <div className="reviews-row-two">
            <Marquee pauseOnHover reverse className="py-2 mt-2 [--duration:46s]">
              {secondRow.map((r) => (
                <ReviewCard key={r.id} review={r} />
              ))}
            </Marquee>
          </div>
        </div>
      </div>
    </section>
  );
}

export default ReviewsSection;
