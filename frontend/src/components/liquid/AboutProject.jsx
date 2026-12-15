import React, { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { Database, Mic, ShieldCheck, Sparkles } from 'lucide-react';
import { cn } from '../prompt-bond/controls';
import { VariableProximity } from '../prompt-bond/text';
import { AnimatedBeam } from './AnimatedBeam';

gsap.registerPlugin(useGSAP, ScrollTrigger);

const CARDS = [
  {
    id: 'retrieval',
    tag: 'Memory • 817 Chunks',
    accentBg: 'bg-[var(--v-pink)]/25 border-[var(--v-pink)]/50 text-[var(--v-ink)]',
    spotColor: 'rgba(240, 164, 204, 0.24)',
    icon: Database,
    title: 'Dual-Engine Hybrid Retrieval',
    body: 'Combines Dense Vector Search with BM25 Lexical Ranking across 817 indexed ordinance chunks, so numeric rules (75% attendance, 9:00 PM curfew) never drift.',
    featured: true,
  },
  {
    id: 'voice',
    tag: 'Voice • LiveKit WebRTC',
    accentBg: 'bg-[var(--v-blue)]/25 border-[var(--v-blue)]/50 text-[var(--v-ink)]',
    spotColor: 'rgba(149, 186, 232, 0.24)',
    icon: Mic,
    title: 'Multilingual WebRTC Voice',
    body: 'LiveKit real-time streaming in English, Telugu, and Hindi with natural interruption handling for fluid, low-latency campus conversations.',
    featured: false,
  },
  {
    id: 'guardrails',
    tag: 'Verify • Citations',
    accentBg: 'bg-[var(--v-olive)]/25 border-[var(--v-olive)]/50 text-[var(--v-ink)]',
    spotColor: 'rgba(168, 188, 117, 0.24)',
    icon: ShieldCheck,
    title: 'Clause-Locked Guardrails',
    body: 'Strict citation verification binds every answer to exact Academic Regulations or Controller of Examinations sections — zero fabricated circulars.',
    featured: false,
  },
];

export const AboutProject = () => {
  const sectionRef = useRef(null);
  const [isMobile, setIsMobile] = useState(
    typeof window === 'undefined' ? false : window.innerWidth < 1024
  );
  const [activeStage, setActiveStage] = useState('retrieve');
  const [beamRefresh, setBeamRefresh] = useState(0);

  useEffect(() => {
    const onResize = () => setIsMobile(window.innerWidth < 1024);
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  useGSAP(
    () => {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

      gsap.from('.about-header', {
        y: 26,
        opacity: 0,
        duration: 0.7,
        ease: 'power3.out',
        clearProps: 'transform',
        scrollTrigger: {
          trigger: sectionRef.current,
          start: 'top 84%',
          once: true,
        },
      });

      gsap.from('.about-bento-card', {
        y: 34,
        scale: 0.96,
        opacity: 0,
        duration: 0.75,
        stagger: 0.14,
        ease: 'power3.out',
        clearProps: 'transform',
        scrollTrigger: {
          trigger: '.about-bento-grid',
          start: 'top 84%',
          once: true,
        },
      });

      gsap.from('.about-pipeline-box', {
        y: 22,
        opacity: 0,
        duration: 0.65,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
        onComplete: () => setBeamRefresh((n) => n + 1),
        scrollTrigger: {
          trigger: '.about-pipeline-box',
          start: 'top 95%',
          once: true,
        },
      });

      gsap.from('.about-pipeline-node', {
        scale: 0.97,
        y: 12,
        duration: 0.5,
        stagger: 0.07,
        ease: 'power3.out',
        clearProps: 'transform',
        onComplete: () => setBeamRefresh((n) => n + 1),
        scrollTrigger: {
          trigger: '.about-pipeline-box',
          start: 'top 95%',
          once: true,
        },
      });
    },
    { scope: sectionRef }
  );

  const panelRef = useRef(null);
  const queryRef = useRef(null);
  const retrieveRef = useRef(null);
  const guardrailRef = useRef(null);
  const answerRef = useRef(null);

  const nodes = [
    {
      id: 'query',
      step: '01',
      label: 'Student Query',
      summary: 'Captures live WebRTC speech or text in EN, తెలుగు, or हिन्दी.',
      detail: 'Spoken EN / తెలుగు / हिन्दी audio or text query captures intent.',
      icon: Mic,
      ref: queryRef,
      dot: 'bg-[var(--v-pink)]',
      ring: 'border-[var(--v-pink)]/65 bg-[var(--v-pink)]/12',
      badge: 'bg-[var(--v-pink)]/18 text-[var(--v-ink)]',
    },
    {
      id: 'retrieve',
      step: '02',
      label: 'Vector + BM25',
      summary: 'Searches 817 indexed SRM-AP ordinance chunks in parallel.',
      detail: 'Parallel dense embeddings + exact clause keyword matching across 817 chunks.',
      icon: Database,
      ref: retrieveRef,
      dot: 'bg-[var(--v-blue)]',
      ring: 'border-[var(--v-blue)]/65 bg-[var(--v-blue)]/12',
      badge: 'bg-[var(--v-blue)]/18 text-[var(--v-ink)]',
    },
    {
      id: 'guardrail',
      step: '03',
      label: 'Ordinance Guardrail',
      summary: 'Verifies exact section citations before generating output.',
      detail: 'Validates section citation confidence and blocks ungrounded assertions.',
      icon: ShieldCheck,
      ref: guardrailRef,
      dot: 'bg-[var(--v-olive)]',
      ring: 'border-[var(--v-olive)]/65 bg-[var(--v-olive)]/12',
      badge: 'bg-[var(--v-olive)]/18 text-[var(--v-ink)]',
    },
    {
      id: 'answer',
      step: '04',
      label: 'Verified Answer & Voice',
      summary: 'Streams cited policy brief & natural voice in < 1.1s.',
      detail: 'Streams cited brief & natural WebRTC speech in under 1.1 seconds.',
      icon: Sparkles,
      ref: answerRef,
      dot: 'bg-[var(--v-yellow)]',
      ring: 'border-[var(--v-yellow)]/70 bg-[var(--v-yellow)]/14',
      badge: 'bg-[var(--v-yellow)]/22 text-[var(--v-ink)]',
    },
  ];

  const handleCardPointerMove = (e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    e.currentTarget.style.setProperty('--mx', `${e.clientX - rect.left}px`);
    e.currentTarget.style.setProperty('--my', `${e.clientY - rect.top}px`);
  };

  const activeNode = nodes.find((n) => n.id === activeStage) ?? nodes[1];

  return (
    <section
      id="about"
      ref={sectionRef}
      className="relative z-10 py-16 sm:py-24 px-4 sm:px-6 lg:px-8 max-w-7xl mx-auto"
    >
      <div className="about-header">
        <h2 className="font-display font-bold text-3xl sm:text-4xl lg:text-5xl text-[var(--v-ink)] tracking-tight leading-[1.08] mb-5 max-w-3xl text-left">
          <VariableProximity
            text="Dual-RAG retrieval and LiveKit voice, built to eliminate hallucination."
            radius={210}
            fromWeight={560}
            toWeight={800}
            className="text-left"
          />
        </h2>
        <p className="text-base sm:text-lg leading-relaxed text-[var(--v-text-2)] max-w-2xl">
          Every answer is grounded in official SRM University-AP sources. NEXi fuses dense vector
          retrieval with lexical ranking, locks each response to the exact Academic Regulations or
          CoE section it cites, and streams over real-time multilingual WebRTC voice.
        </p>
      </div>

      {/* Bento Grid with GSAP stagger & cursor radial spotlight */}
      <div className="about-bento-grid grid grid-cols-1 lg:grid-cols-2 gap-5 lg:gap-6 mt-12 sm:mt-14">
        {CARDS.map((card) => {
          const CardIcon = card.icon;
          return (
            <div
              key={card.id}
              onPointerMove={handleCardPointerMove}
              className={cn(
                'about-bento-card group liquid-card relative overflow-hidden rounded-[24px] p-6 sm:p-8 min-h-[250px] flex flex-col justify-between transition-all duration-300 hover:-translate-y-1',
                card.featured ? 'lg:col-span-2' : ''
              )}
              style={{ '--spot': card.spotColor }}
            >
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 opacity-0 group-hover:opacity-100 transition-opacity duration-300"
                style={{
                  background:
                    'radial-gradient(360px circle at var(--mx, 50%) var(--my, 50%), var(--spot), transparent 70%)',
                }}
              />

              <div className="relative z-10 flex items-center justify-between gap-2 mb-6">
                <span
                  className={cn(
                    'inline-flex items-center gap-1.5 px-3 py-1 rounded-full border text-[11px] font-mono font-medium transition-transform duration-300 group-hover:scale-105',
                    card.accentBg
                  )}
                >
                  <CardIcon className="w-3.5 h-3.5" aria-hidden="true" />
                  {card.tag}
                </span>
              </div>

              <div className="relative z-10 max-w-xl">
                <h3 className="font-display font-bold text-xl sm:text-2xl text-[var(--v-ink)] leading-snug mb-3">
                  {card.title}
                </h3>
                <p className="text-sm sm:text-base leading-relaxed text-[var(--v-text-2)]">
                  {card.body}
                </p>
              </div>
            </div>
          );
        })}
      </div>

      {/* Interactive AnimatedBeam Pipeline Strip */}
      <div className="about-pipeline-box mt-8 sm:mt-10">
        <div className="liquid-surface rounded-[28px] p-5 sm:p-8 relative overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-6">
            <span className="font-mono text-[11px] uppercase tracking-widest text-[var(--v-text-2)]">
              Interactive Pipeline Flow
            </span>
            <span className="font-mono text-[11px] text-[var(--v-text-2)]">
              Hover or tap any stage to inspect
            </span>
          </div>

          <div
            ref={panelRef}
            className="relative grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 lg:gap-7 items-stretch"
          >
            {nodes.map((node) => {
              const NodeIcon = node.icon;
              const isSelected = activeStage === node.id;
              return (
                <button
                  key={node.id}
                  ref={node.ref}
                  type="button"
                  onMouseEnter={() => setActiveStage(node.id)}
                  onFocus={() => setActiveStage(node.id)}
                  onClick={() => setActiveStage(node.id)}
                  aria-pressed={isSelected}
                  className={cn(
                    'about-pipeline-node relative z-10 flex flex-col justify-between gap-3 rounded-[20px] border p-4 sm:p-5 text-left transition-all duration-200 cursor-pointer h-full',
                    isSelected
                      ? cn('shadow-md', node.ring)
                      : 'border-[var(--v-border)] bg-[var(--v-paper)]/95 hover:bg-[var(--v-beige)]/70'
                  )}
                >
                  <div className="flex items-center justify-between gap-2 w-full">
                    <span className={cn('inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-mono font-semibold', node.badge)}>
                      <span className={cn('w-2 h-2 rounded-full shrink-0', node.dot)} aria-hidden="true" />
                      {node.step}
                    </span>
                    <span className="w-8 h-8 rounded-xl border border-[var(--v-border)] bg-[var(--v-canvas)]/80 flex items-center justify-center text-[var(--v-ink)] shrink-0">
                      <NodeIcon className="w-4 h-4" aria-hidden="true" />
                    </span>
                  </div>

                  <div>
                    <div className="font-display font-bold text-sm sm:text-[15px] text-[var(--v-ink)] leading-snug">
                      {node.label}
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-[var(--v-text-2)]">
                      {node.summary}
                    </p>
                  </div>
                </button>
              );
            })}

            {!isMobile && (
              <>
                <AnimatedBeam
                  containerRef={panelRef}
                  fromRef={queryRef}
                  toRef={retrieveRef}
                  edgeToEdge
                  refreshSignal={beamRefresh}
                  pathWidth={2}
                  pathOpacity={0.28}
                  gradientStartColor="#F0A4CC"
                  gradientStopColor="#95BAE8"
                  duration={3.2}
                />
                <AnimatedBeam
                  containerRef={panelRef}
                  fromRef={retrieveRef}
                  toRef={guardrailRef}
                  edgeToEdge
                  refreshSignal={beamRefresh}
                  pathWidth={2}
                  pathOpacity={0.28}
                  gradientStartColor="#95BAE8"
                  gradientStopColor="#A8BC75"
                  delay={0.35}
                  duration={3.2}
                />
                <AnimatedBeam
                  containerRef={panelRef}
                  fromRef={guardrailRef}
                  toRef={answerRef}
                  edgeToEdge
                  refreshSignal={beamRefresh}
                  pathWidth={2}
                  pathOpacity={0.28}
                  gradientStartColor="#A8BC75"
                  gradientStopColor="#F1D369"
                  delay={0.7}
                  duration={3.2}
                />
              </>
            )}
          </div>

          <div className="mt-5 pt-3.5 border-t border-[var(--v-border)] flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--v-text-2)]">
            <span className="inline-flex items-center gap-2 font-mono font-semibold text-[var(--v-ink)]">
              <span className={cn('w-2 h-2 rounded-full', activeNode.dot)} aria-hidden="true" />
              Stage {activeNode.step} · {activeNode.label}:
            </span>
            <span className="flex-1 min-w-[200px]">{activeNode.detail}</span>
          </div>
        </div>
      </div>
    </section>
  );
};

export default AboutProject;
