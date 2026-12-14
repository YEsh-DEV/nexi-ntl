import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Mic, MicOff, Volume2, Languages, Loader2, AlertCircle } from 'lucide-react';
import { motion } from 'motion/react';
import { PromptBondScene } from '../prompt-bond/PromptBond';
import { useLiveKit } from '../../hooks/useLiveKit';
import { cn } from '../prompt-bond/controls';

const LANG_PILLS = [
  { code: 'en', label: 'English' },
  { code: 'te', label: 'తెలుగు' },
  { code: 'hi', label: 'हिन्दी' },
];

export function SandboxSection({ voiceOpenRequestCount }) {
  const requestedRef = useRef(voiceOpenRequestCount);
  const [selectedLanguage, setSelectedLanguage] = useState('en');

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

  // Auto-connect voice when the Hero CTA increments voiceOpenRequestCount
  useEffect(() => {
    if (voiceOpenRequestCount != null && voiceOpenRequestCount > (requestedRef.current ?? 0)) {
      if (voiceStatus === 'disconnected') {
        connectVoice();
      }
    }
    requestedRef.current = voiceOpenRequestCount;
  }, [voiceOpenRequestCount, voiceStatus, connectVoice]);

  const handleToggleVoice = useCallback(() => {
    if (voiceStatus === 'connected' || voiceStatus === 'connecting') {
      disconnectVoice();
    } else {
      connectVoice();
    }
  }, [voiceStatus, connectVoice, disconnectVoice]);

  const headerTint = voiceStatus === 'connected'
    ? 'bg-[var(--v-blue)]/10 border-[var(--v-blue)]/40'
    : 'bg-[var(--v-paper)] border-[var(--v-border)]';

  return (
    <section
      id="sandbox"
      className="scroll-mt-20 py-12 sm:py-24 px-4 sm:px-8 lg:px-12 max-w-7xl mx-auto bg-[var(--v-canvas)]"
    >
      {/* Compact header bar above the framed stage (never overlapping PromptBondScene) */}
      <header className="mb-6 flex flex-col items-start gap-2">
        <div className={cn(
          'inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-display font-medium border',
          headerTint,
          voiceStatus === 'connected' ? 'text-[var(--v-blue)]' : 'text-[var(--v-text-2)]'
        )}>
          <span className="w-2 h-2 rounded-full bg-current animate-pulse" aria-hidden="true" />
          Live Campus Sandbox
        </div>
        <p className="text-sm text-[var(--v-text-2)] max-w-xl leading-relaxed">
          Ask in the living prompt below, drag surrounding policy nodes, or switch on live WebRTC voice.
        </p>
      </header>

      {/* LiveKit Voice Bar */}
      <div className={cn(
        'flex w-full items-center justify-between gap-3 rounded-full border border-[var(--v-border)] px-4 py-2.5',
        voiceStatus === 'connected' ? 'bg-[var(--v-blue)]/5 border-[var(--v-blue)]/30' : 'bg-[var(--v-paper)]'
      )}>
        <div className="flex items-center gap-2">
          <Languages className="w-3.5 h-3.5 shrink-0 text-[var(--v-text-2)]" aria-hidden="true" />
          <span className="text-xs font-display font-medium text-[var(--v-text)] shrink-0">Language</span>
          <div className="flex items-center gap-1">
            {LANG_PILLS.map((lang) => (
              <button
                key={lang.code}
                type="button"
                onClick={() => setSelectedLanguage(lang.code)}
                aria-pressed={selectedLanguage === lang.code}
                className={cn(
                  'shrink-0 rounded-full border px-2.5 py-0.5 text-[10px] font-display font-medium transition-colors',
                  selectedLanguage === lang.code
                    ? 'bg-[var(--v-pink)] border-[var(--v-pink)] text-[var(--v-on-accent)]'
                    : 'border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text-2)] hover:bg-[var(--v-beige)]'
                )}
              >
                {lang.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleToggleVoice}
            disabled={voiceStatus === 'error'}
            aria-pressed={isVoiceActive}
            className={cn(
              'inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-xs font-display font-medium border transition-all',
              voiceStatus === 'connecting'
                ? 'border-[var(--v-yellow)] bg-[var(--v-yellow)]/10 text-[var(--v-yellow-deep)] animate-pulse'
                : voiceStatus === 'connected'
                ? 'border-[var(--v-pink)] bg-[var(--v-pink)] text-[var(--v-on-accent)]'
                : 'border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text-2)] hover:bg-[var(--v-beige)]'
            )}
          >
            {voiceStatus === 'connecting' ? (
              <Loader2 className="w-3 h-3 shrink-0 animate-spin" />
            ) : null}
            <span className="shrink-0 whitespace-nowrap">
              {voiceStatus === 'connecting' ? 'Connecting…' : isVoiceActive ? 'End Voice Call' : 'Start Live Voice'}
            </span>
          </button>

          {voiceStatus === 'connected' && (
            <button
              type="button"
              onClick={toggleMute}
              aria-label={isMuted ? 'Unmute microphone' : 'Mute microphone'}
              aria-pressed={isMuted}
              className="p-1.5 rounded-full border border-[var(--v-border)] bg-[var(--v-paper)] text-[var(--v-text)] hover:bg-[var(--v-beige)] transition-colors shrink-0"
            >
              {isMuted ? (
                <MicOff className="w-3.5 h-3.5 shrink-0" />
              ) : (
                <Mic className="w-3.5 h-3.5 shrink-0" />
              )}
            </button>
          )}

          {voiceStatus === 'error' && voiceError && (
            <div className="flex items-center gap-1 px-2 py-1 rounded-full bg-rose-50/60 border border-rose-100 text-rose-700 text-[10px] font-mono shrink-0 animate-pulse">
              <AlertCircle className="w-3 h-3 shrink-0" />
              <span className="whitespace-nowrap">{voiceError}</span>
            </div>
          )}
        </div>
      </div>

      {/* Audio-reactive glow ring proportional to audioLevel & isAgentSpeaking */}
      <div className="mt-3 flex items-center justify-center">
        <motion.div
          className="relative shrink-0"
          style={{
            width: 44 + audioLevel * 28,
            height: 44 + audioLevel * 28,
          }}
        >
          <div
            className="absolute inset-0 rounded-full"
            style={{
              boxShadow: `0 0 ${16 + audioLevel * 24}px ${
                isAgentSpeaking ? 'var(--v-pink)' : 'var(--v-blue)'
              }${Math.min(0.35 + audioLevel, 0.8)}`,
            }}
            aria-hidden="true"
          />
          <div
            className="absolute inset-0 rounded-full border border-current p-[1px]"
            style={{
              opacity: 0.35 + audioLevel * 0.5,
              borderColor: isAgentSpeaking ? 'var(--v-pink)' : 'var(--v-blue)',
            }}
            aria-hidden="true"
          />
        </motion.div>
      </div>

      {/* Framed PromptBond container */}
      <div className="relative w-full h-[760px] sm:h-[820px] lg:h-[860px] rounded-[28px] overflow-hidden border border-[var(--v-border)] shadow-[var(--v-shadow-soft)]">
        <PromptBondScene className="!h-full !w-full" />
      </div>
    </section>
  );
}
