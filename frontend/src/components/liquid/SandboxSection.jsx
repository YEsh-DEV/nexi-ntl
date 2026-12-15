import React, { useCallback, useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { useGSAP } from '@gsap/react';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { Mic, MicOff, Languages, Loader2, AlertCircle } from 'lucide-react';
import { PromptBondScene } from '../prompt-bond/PromptBond';
import { useLiveKit } from '../../hooks/useLiveKit';
import { cn } from '../prompt-bond/controls';
import { VariableProximity } from '../prompt-bond/text';

gsap.registerPlugin(useGSAP, ScrollTrigger);

const LANG_PILLS = [
  { code: 'en', label: 'English' },
  { code: 'te', label: 'తెలుగు' },
  { code: 'hi', label: 'हिन्दी' },
];

export function SandboxSection({ voiceOpenRequestCount = 0 }) {
  const sectionRef = useRef(null);
  const lastHandledRequestRef = useRef(0);
  const [selectedLanguage, setSelectedLanguage] = useState('en');

  useGSAP(
    () => {
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
      gsap.from('.sandbox-reveal', {
        y: 28,
        scale: 0.985,
        opacity: 0,
        duration: 0.75,
        stagger: 0.14,
        ease: 'power3.out',
        clearProps: 'transform',
        scrollTrigger: {
          trigger: sectionRef.current,
          start: 'top 84%',
          once: true,
        },
      });
    },
    { scope: sectionRef }
  );

  const {
    status: voiceStatus,
    isMuted,
    audioLevel,
    isAgentSpeaking,
    errorMessage: voiceError,
    connect: connectVoice,
    disconnect: disconnectVoice,
    toggleMute,
  } = useLiveKit({
    language: selectedLanguage,
    onError: (err) => {
      console.warn('LiveKit voice session error:', err.message);
    },
  });

  const isVoiceActive = voiceStatus === 'connected';

  // Trigger LiveKit connection only when Hero CTA increments request count
  useEffect(() => {
    if (voiceOpenRequestCount > lastHandledRequestRef.current) {
      lastHandledRequestRef.current = voiceOpenRequestCount;
      if (voiceStatus === 'disconnected' || voiceStatus === 'error') {
        connectVoice();
      }
    }
  }, [voiceOpenRequestCount, voiceStatus, connectVoice]);

  const handleToggleVoice = useCallback(() => {
    if (voiceStatus === 'connected' || voiceStatus === 'connecting') {
      disconnectVoice();
    } else {
      connectVoice();
    }
  }, [voiceStatus, connectVoice, disconnectVoice]);

  const pulseScale = 1 + Math.min(0.45, audioLevel * 0.65);
  const haloColor = isAgentSpeaking ? 'rgba(240, 164, 204, 0.55)' : 'rgba(149, 186, 232, 0.55)';

  return (
    <section
      id="sandbox"
      ref={sectionRef}
      className="relative z-10 scroll-mt-20 py-14 sm:py-20 px-4 sm:px-6 lg:px-8 max-w-7xl mx-auto"
    >
      {/* Compact header + LiveKit Voice Bar neatly above PromptBondScene */}
      <div className="sandbox-reveal mb-6 flex flex-col lg:flex-row lg:items-end justify-between gap-5">
        <div className="space-y-2">
          <h2 className="font-display font-bold text-2xl sm:text-3xl lg:text-4xl text-[var(--v-ink)] tracking-tight text-left">
            <VariableProximity
              text="Ask NEXi in text or real-time voice"
              radius={200}
              fromWeight={560}
              toWeight={800}
              className="text-left"
            />
          </h2>
          <p className="text-sm sm:text-base text-[var(--v-text-2)] max-w-xl leading-relaxed">
            Type any SRM-AP policy question below, drag floating knowledge nodes, or connect a live multilingual WebRTC call.
          </p>
        </div>

        {/* Sleek Voice Controls Bar */}
        <div className="liquid-surface rounded-2xl sm:rounded-full px-4 py-2.5 flex flex-wrap items-center gap-2.5 self-start lg:self-auto">
          <div className="flex items-center gap-1.5">
            <Languages className="w-3.5 h-3.5 shrink-0 text-[var(--v-text-2)]" aria-hidden="true" />
            {LANG_PILLS.map((lang) => (
              <button
                key={lang.code}
                type="button"
                onClick={() => setSelectedLanguage(lang.code)}
                aria-pressed={selectedLanguage === lang.code}
                className={cn(
                  'shrink-0 rounded-full border px-2.5 py-1 text-[11px] font-display font-medium transition-colors cursor-pointer',
                  selectedLanguage === lang.code
                    ? 'bg-[var(--v-pink)] border-[var(--v-pink)] text-[var(--v-on-accent)]'
                    : 'border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text-2)] hover:bg-[var(--v-beige)]'
                )}
              >
                {lang.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleToggleVoice}
              aria-pressed={isVoiceActive}
              className={cn(
                'inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs font-display font-semibold border transition-all cursor-pointer',
                voiceStatus === 'connecting'
                  ? 'border-[var(--v-yellow)] bg-[var(--v-yellow)]/20 text-[var(--v-ink)] animate-pulse'
                  : isVoiceActive
                  ? 'border-[var(--v-blue)] bg-[var(--v-blue)] text-[var(--v-on-accent)]'
                  : 'border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text)] hover:bg-[var(--v-beige)]'
              )}
              style={
                isVoiceActive
                  ? {
                      boxShadow: `0 0 ${Math.round(10 + audioLevel * 18)}px ${haloColor}`,
                    }
                  : undefined
              }
            >
              {voiceStatus === 'connecting' ? (
                <Loader2 className="w-3.5 h-3.5 shrink-0 animate-spin" />
              ) : (
                <Mic
                  className="w-3.5 h-3.5 shrink-0 transition-transform"
                  style={isVoiceActive ? { transform: `scale(${pulseScale.toFixed(2)})` } : undefined}
                />
              )}
              <span className="whitespace-nowrap">
                {voiceStatus === 'connecting'
                  ? 'Connecting…'
                  : isVoiceActive
                  ? isAgentSpeaking
                    ? 'NEXi Speaking • End'
                    : 'Connected • End Call'
                  : 'Start Live Voice'}
              </span>
            </button>

            {isVoiceActive && (
              <button
                type="button"
                onClick={toggleMute}
                aria-label={isMuted ? 'Unmute microphone' : 'Mute microphone'}
                aria-pressed={isMuted}
                className="p-2 rounded-full border border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text)] hover:bg-[var(--v-beige)] transition-colors cursor-pointer"
              >
                {isMuted ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
              </button>
            )}
          </div>

          {voiceStatus === 'error' && voiceError && (
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[var(--v-pink)]/20 border border-[var(--v-pink)]/40 text-[var(--v-ink)] text-[11px] font-mono">
              <AlertCircle className="w-3.5 h-3.5 shrink-0" />
              <span>Voice offline ({voiceError})</span>
            </div>
          )}
        </div>
      </div>

      {/* Framed PromptBond Interactive Workspace */}
      <div className="sandbox-reveal relative w-full h-[760px] sm:h-[820px] lg:h-[860px] rounded-[28px] overflow-hidden border border-[var(--v-border)] shadow-[var(--v-shadow-soft)]">
        <PromptBondScene className="!h-full !w-full" />
      </div>
    </section>
  );
}

export default SandboxSection;
