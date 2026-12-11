import React, { useRef } from 'react';
import { ArrowPathIcon } from '@heroicons/react/24/outline';
import { MatchResponse } from '../services/api';
import {
  gsap,
  MOTION_QUERIES,
  ScrollTrigger,
  useGSAP,
} from '../utils/gsap';
import FitFormulaStrip from './results/FitFormulaStrip';
import InjectionNotice from './results/InjectionNotice';
import JobMatchCard from './results/JobMatchCard';

interface AnalysisResultsProps {
  result: MatchResponse;
  onNewAnalysis?: () => void;
  onFeedbackSaved?: () => void;
}

const AnalysisResults: React.FC<AnalysisResultsProps> = ({
  result,
  onNewAnalysis,
  onFeedbackSaved,
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const matches = result.matches || [];
  const removedLines = result.injection_removed ?? [];
  const skippedCount = result.skipped ? Object.keys(result.skipped).length : 0;
  const isPastedRun =
    !result.retrieved && matches.some((m) => m.jd === 'pasted');

  useGSAP(
    () => {
      if (!rootRef.current) return;
      const mm = gsap.matchMedia();

      mm.add(
        MOTION_QUERIES,
        (context) => {
          if (!context.conditions?.canAnimate || !rootRef.current) return;

          const snapInt = gsap.utils.snap(1);
          const tl = gsap.timeline({ defaults: { ease: 'power3.out' } });

          tl.from('[data-result-card]', {
            y: 16,
            opacity: 0.85,
            duration: 0.46,
            stagger: 0.065,
            clearProps: 'transform,opacity',
          }).from(
            '[data-score-bar]',
            {
              scaleX: 0,
              transformOrigin: 'left center',
              duration: 0.58,
              stagger: 0.02,
              ease: 'power2.out',
              clearProps: 'transform',
            },
            0.16
          );

          const arcs = gsap.utils.toArray<SVGCircleElement>(
            '[data-fit-ring-arc]',
            rootRef.current
          );
          arcs.forEach((arc, i) => {
            const circ = Number(arc.dataset.circumference || 163.36);
            const targetOffset = Number(arc.dataset.targetOffset || 0);
            tl.fromTo(
              arc,
              { strokeDashoffset: circ },
              {
                strokeDashoffset: targetOffset,
                duration: 0.85,
                ease: 'power3.out',
              },
              0.12 + i * 0.075
            );
          });

          const nums = gsap.utils.toArray<HTMLElement>(
            '[data-fit-number]',
            rootRef.current
          );
          nums.forEach((numEl, i) => {
            const target = Number(numEl.dataset.targetFit || 0);
            const state = { val: 0 };
            tl.to(
              state,
              {
                val: target,
                duration: 0.8,
                ease: 'power2.out',
                onUpdate: () => {
                  numEl.textContent = String(snapInt(state.val));
                },
              },
              0.12 + i * 0.075
            );
          });

          requestAnimationFrame(() => {
            ScrollTrigger.refresh();
          });

          return () => {
            arcs.forEach((arc) => {
              if (arc.dataset.targetOffset) {
                arc.style.strokeDashoffset = arc.dataset.targetOffset;
              }
            });
            nums.forEach((numEl) => {
              if (numEl.dataset.targetFit) {
                numEl.textContent = numEl.dataset.targetFit;
              }
            });
          };
        },
        rootRef
      );

      return () => mm.revert();
    },
    {
      scope: rootRef,
      dependencies: [result.run_id, result.as_of, matches.length],
      revertOnUpdate: true,
    }
  );

  return (
    <div ref={rootRef} className="w-full space-y-5">
      {/* Results Summary Bento Card */}
      <div
        data-result-card
        className="bento-card p-6 sm:p-8 space-y-4"
      >
        <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
          <div className="space-y-2 min-w-0">
            <h2 className="text-[26px] sm:text-[30px] leading-[1.15] text-ink">
              {isPastedRun
                ? 'Your CV against the pasted job'
                : `Top ${matches.length} of ${result.pool} jobs for your CV`}
            </h2>
            <p className="text-[14px] text-muted tabular-nums">
              {typeof result.run_id === 'number' ? `Run ${result.run_id}. ` : ''}
              Matched in {result.seconds.toFixed(1)} seconds; experience counted up to {result.as_of}.
            </p>
            {skippedCount > 0 && (
              <p className="text-[13px] text-pot">
                {skippedCount} candidate posting{skippedCount === 1 ? '' : 's'}{' '}
                skipped during scoring due to incomplete job schema.
              </p>
            )}
          </div>

          {onNewAnalysis && (
            <button
              type="button"
              onClick={onNewAnalysis}
              className="btn-secondary shrink-0 w-full sm:w-auto"
            >
              <ArrowPathIcon className="w-4 h-4" aria-hidden="true" />
              <span>Match another CV</span>
            </button>
          )}
        </div>

        {/* Fit Score Formula Strip */}
        <FitFormulaStrip />
      </div>

      {/* Calm Notice When Injection Guard Removed Lines */}
      <InjectionNotice items={removedLines} />

      {/* Ranked Job Cards */}
      {matches.length === 0 ? (
        <div
          data-result-card
          className="bento-card p-8 text-center space-y-2"
        >
          {result.retrieved && result.pool === 0 ? (
            // the search found no open job: every candidate closed before the "experience up to" date
            <>
              <p className="text-[17px] font-medium text-ink">
                No open jobs on {result.as_of}.
              </p>
              <p className="text-[15px] text-muted">
                Tick Include closed jobs, or choose an earlier Experience up to date.
              </p>
            </>
          ) : (
            <>
              <p className="text-[17px] font-medium text-ink">
                No matching jobs were returned for this CV.
              </p>
              <p className="text-[15px] text-muted">
                Upload a fuller CV or increase the number of returned jobs.
              </p>
            </>
          )}
        </div>
      ) : (
        <div className="space-y-5">
          {matches.map((match, index) => (
            <JobMatchCard
              key={`${result.run_id ?? result.as_of}-${match.jd}-${index}`}
              match={match}
              rank={index + 1}
              runId={result.run_id}
              initialFeedback={result.feedback?.[match.jd]}
              onFeedbackSaved={onFeedbackSaved}
              weights={result.weights}
              asOf={result.as_of}
            />
          ))}
        </div>
      )}
    </div>
  );
};

export default AnalysisResults;
