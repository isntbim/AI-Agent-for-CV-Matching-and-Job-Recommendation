import React, { useEffect, useMemo, useRef } from 'react';
import { CheckCircleIcon, ClockIcon } from '@heroicons/react/24/outline';
import { PipelineStep } from '../services/api';
import { gsap, MOTION_QUERIES, useGSAP } from '../utils/gsap';

export const PIPELINE_STEPS: {
  key: PipelineStep;
  label: string;
  detail: string;
}[] = [
  {
    key: 'extract',
    label: 'Reading the CV',
    detail: 'QLoRA Qwen2.5-7B structured extraction and quote verification',
  },
  {
    key: 'retrieve',
    label: 'Searching all jobs',
    detail: 'Hybrid BGE-M3 dense vectors and BM25 lexical fusion (top 20)',
  },
  {
    key: 'score',
    label: 'Scoring each job',
    detail: 'Deterministic V3.1 rules across seven weighted axes',
  },
  {
    key: 'rank',
    label: 'Ranking candidates',
    detail: 'hybrid_qwen_v1 logistic blend with Qwen3-Embedding-4B cosines',
  },
];

const STEP_PROGRESS: Record<PipelineStep, number> = {
  extract: 0.24,
  retrieve: 0.52,
  score: 0.78,
  rank: 0.94,
};

const PASTED_STEP_PROGRESS: Partial<Record<PipelineStep, number>> = {
  extract: 0.3,
  score: 0.66,
  rank: 0.94,
};

export interface MatchProgressProps {
  heading: string;
  isPastedMode: boolean;
  elapsedSeconds: number;
  activeStep: PipelineStep | null;
  completedSteps: Partial<Record<PipelineStep, number>>;
  streamTokens: number;
  streamTail: string;
  skippedLabel?: string;
  skippedDetail?: string;
}

const MatchProgress: React.FC<MatchProgressProps> = ({
  heading,
  isPastedMode,
  elapsedSeconds,
  activeStep,
  completedSteps,
  streamTokens,
  streamTail,
  skippedLabel = 'Using your job description',
  skippedDetail = 'Corpus search skipped — scoring your pasted posting directly',
}) => {
  const streamCardRef = useRef<HTMLDivElement | null>(null);
  const streamBarRef = useRef<HTMLDivElement | null>(null);
  const tokenPreRef = useRef<HTMLPreElement | null>(null);

  const completedCount = Object.keys(completedSteps).length;
  const totalActiveStages = isPastedMode ? 3 : PIPELINE_STEPS.length;
  const streamProgressRatio = useMemo(() => {
    const clampRatio = gsap.utils.clamp(0.08, 1);
    const progressTable = isPastedMode ? PASTED_STEP_PROGRESS : STEP_PROGRESS;
    if (activeStep && progressTable[activeStep]) {
      return clampRatio(progressTable[activeStep]!);
    }
    if (completedCount > 0) {
      return clampRatio((completedCount / totalActiveStages) * 0.96);
    }
    return 0.12;
  }, [activeStep, completedCount, isPastedMode, totalActiveStages]);

  useGSAP(
    () => {
      if (!streamCardRef.current) return;
      const mm = gsap.matchMedia();
      mm.add(
        MOTION_QUERIES,
        (context) => {
          if (!context.conditions?.canAnimate) return;
          gsap.from('[data-stream-step]', {
            y: 10,
            opacity: 0.85,
            duration: 0.34,
            stagger: 0.05,
            ease: 'power2.out',
            clearProps: 'transform,opacity',
          });
        },
        streamCardRef
      );
      return () => mm.revert();
    },
    { scope: streamCardRef }
  );

  useEffect(() => {
    if (tokenPreRef.current && streamTail) {
      tokenPreRef.current.scrollTop = tokenPreRef.current.scrollHeight;
    }
  }, [streamTail]);

  useGSAP(
    () => {
      if (!streamCardRef.current) return;
      const mm = gsap.matchMedia();
      mm.add(
        MOTION_QUERIES,
        (context) => {
          if (!context.conditions?.canAnimate) return;
          if (streamBarRef.current) {
            gsap.to(streamBarRef.current, {
              scaleX: streamProgressRatio,
              transformOrigin: 'left center',
              duration: 0.45,
              ease: 'power2.out',
            });
          }
          gsap.to('[data-step-pulse="true"]', {
            scale: 1.45,
            opacity: 0.35,
            duration: 0.65,
            repeat: -1,
            yoyo: true,
            ease: 'sine.inOut',
          });
        },
        streamCardRef
      );
      return () => mm.revert();
    },
    {
      scope: streamCardRef,
      dependencies: [activeStep, streamProgressRatio],
      revertOnUpdate: true,
    }
  );

  return (
    <div
      ref={streamCardRef}
      className="bento-card bento-card--highlight p-6 sm:p-8 space-y-6"
    >
      <div className="space-y-4 pb-4 border-b border-hairline">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-1">
            <h2 className="text-[21px] leading-snug text-ink">{heading}</h2>
            <p className="text-[14px] text-muted">
              Streaming live progress over{' '}
              <span className="font-mono">/api/match/stream</span>
            </p>
          </div>
          <div
            aria-hidden="true"
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-ctrl bg-ground border border-hairline font-mono text-[13px] text-ink tabular-nums"
          >
            <ClockIcon className="w-4 h-4 text-accent-text" />
            <span>{elapsedSeconds}&nbsp;s</span>
            {streamTokens > 0 && (
              <>
                <span className="text-muted">·</span>
                <span
                  data-live-token-badge
                  className="text-accent-text font-medium"
                >
                  {streamTokens} tokens
                </span>
              </>
            )}
          </div>
        </div>

        {/* Smooth compositor-scaled pipeline progress bar */}
        <div
          aria-hidden="true"
          className="h-1.5 w-full rounded-full bg-surface overflow-hidden"
        >
          <div
            ref={streamBarRef}
            className="h-full w-full rounded-full bar-brand origin-left"
            style={{ transform: `scaleX(${streamProgressRatio})` }}
          />
        </div>
      </div>

      {/* 4-Stage Checklist */}
      <ol className="grid grid-cols-1 sm:grid-cols-2 gap-3">
        {PIPELINE_STEPS.map((step, idx) => {
          const isSkipped = isPastedMode && step.key === 'retrieve';
          const doneTime = completedSteps[step.key];
          const isDone = !isSkipped && typeof doneTime === 'number';
          const isCurrent = !isSkipped && activeStep === step.key;
          const stepLabel = isSkipped
            ? skippedLabel
            : isPastedMode && step.key === 'score'
              ? 'Scoring your job'
              : step.label;
          const stepDetail = isSkipped ? skippedDetail : step.detail;

          return (
            <li
              key={step.key}
              data-stream-step
              className={`rounded-panel border p-4 space-y-1.5 transition-colors ${
                isDone
                  ? 'bg-good-bg/60 border-good-line'
                  : isCurrent
                    ? 'bg-accent-soft border-accent-line'
                    : isSkipped
                      ? 'bg-ground border-hairline'
                      : 'bg-surface border-hairline border-dashed'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[12px] text-muted">
                  0{idx + 1}
                </span>
                {isSkipped ? (
                  <span className="font-mono text-[12px] px-2 py-0.5 rounded bg-accent-soft/75 border border-accent-line text-accent-text">
                    Skipped
                  </span>
                ) : isDone ? (
                  <span className="inline-flex items-center gap-1 font-mono text-[12px] text-good tabular-nums">
                    <CheckCircleIcon className="w-4 h-4" aria-hidden="true" />
                    <span>{doneTime.toFixed(2)}&nbsp;s</span>
                  </span>
                ) : isCurrent ? (
                  <span className="inline-flex items-center gap-1.5 font-mono text-[12px] text-accent-text font-medium">
                    <span
                      aria-hidden="true"
                      data-step-pulse="true"
                      className="w-2 h-2 rounded-full bg-accent inline-block"
                    />
                    <span>In progress…</span>
                  </span>
                ) : (
                  <span className="font-mono text-[12px] text-muted">
                    Queued
                  </span>
                )}
              </div>
              <p className="text-[15px] font-medium text-ink">{stepLabel}</p>
              <p className="text-[13px] text-muted leading-relaxed">
                {stepDetail}
              </p>
            </li>
          );
        })}
      </ol>

      {/* Visual-only Live Extractor Token Counter & Streamed JSON Preview */}
      {streamTail && (
        <div
          aria-hidden="true"
          className="rounded-panel border border-accent-line bg-ground overflow-hidden"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-accent-soft/75 border-b border-accent-line text-[12px] font-mono">
            <span className="inline-flex items-center gap-2 text-accent-text font-medium">
              <span
                data-step-pulse="true"
                className="w-2 h-2 rounded-full bg-accent inline-block"
              />
              <span>qwen-v4 live structured JSON preview</span>
            </span>
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-card border border-accent-line text-accent-text font-medium tabular-nums">
              <span data-live-token-count>{streamTokens}</span>
              <span>tokens</span>
            </span>
          </div>
          <pre
            ref={tokenPreRef}
            data-live-token-tail
            className="p-4 font-mono text-[12.5px] leading-relaxed text-ink max-h-56 overflow-y-auto whitespace-pre-wrap [overflow-wrap:anywhere] m-0"
          >
            {streamTail}
          </pre>
        </div>
      )}
    </div>
  );
};

export default MatchProgress;
