// Expandable seven-dimension rule breakdown with radar toggle and per-check bars.
import React, { useState } from 'react';
import { ChevronDownIcon, ChevronUpIcon } from '@heroicons/react/24/outline';
import {
  DIMENSION_WEIGHTS,
  SCORE_DIMENSIONS,
  ScoreDimension,
} from '../../services/api';
import SevenAxisRadar from './SevenAxisRadar';
import { DIMENSION_LABELS } from './labels';

interface DimensionBreakdownProps {
  scores: Record<ScoreDimension, number>;
  unscored: Set<ScoreDimension>;
  weights?: Record<ScoreDimension, number>;
  defaultOpen: boolean;
}

const DimensionBreakdown: React.FC<DimensionBreakdownProps> = ({
  scores,
  unscored,
  weights,
  defaultOpen,
}) => {
  const [showRadar, setShowRadar] = useState(defaultOpen);

  const getDimensionWeight = (dim: ScoreDimension): number => {
    const custom = weights?.[dim];
    return typeof custom === 'number' && Number.isFinite(custom)
      ? Math.round(custom * 100)
      : DIMENSION_WEIGHTS[dim];
  };

  return (
    <section className="space-y-4 min-w-0 border-t border-hairline pt-5">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h4 className="text-[15px] font-semibold text-ink">Seven checks</h4>
          <p className="text-[13px] text-muted leading-snug mt-0.5">
            Each out of 100. They explain the fit; they do not set it.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowRadar((prev) => !prev)}
          aria-expanded={showRadar}
          className="inline-flex items-center gap-1 min-h-[44px] px-1 text-[13px] font-medium text-muted hover:text-ink transition-colors shrink-0"
        >
          <span>{showRadar ? 'Hide chart' : 'Show chart'}</span>
          {showRadar ? (
            <ChevronUpIcon className="w-4 h-4" aria-hidden="true" />
          ) : (
            <ChevronDownIcon className="w-4 h-4" aria-hidden="true" />
          )}
        </button>
      </div>

      {showRadar && (
        <div className="max-w-[360px]">
          <SevenAxisRadar scores={scores} unscored={unscored} />
        </div>
      )}

      <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-10 gap-y-3.5">
        {SCORE_DIMENSIONS.map((dim) => {
          const isUnscored = unscored.has(dim);
          const rawScore = scores[dim] ?? 0;
          return (
            <div key={dim} className="space-y-1.5">
              <div className="flex items-baseline justify-between gap-2 text-[14px]">
                <dt className={isUnscored ? 'text-muted' : 'text-ink font-medium'}>
                  {DIMENSION_LABELS[dim]}{' '}
                  <span className="text-[12px] text-muted font-normal">
                    weight {getDimensionWeight(dim)}
                  </span>
                </dt>
                <dd
                  className={`tabular-nums ${
                    isUnscored ? 'text-[13px] text-muted' : 'text-ink font-medium'
                  }`}
                >
                  {isUnscored ? 'not scored' : Math.round(rawScore)}
                </dd>
              </div>
              <div className="w-full h-1.5 rounded-full bg-surface overflow-hidden">
                {isUnscored ? (
                  <div className="w-full h-full border-t border-dashed border-hairline-strong" />
                ) : (
                  <div
                    data-score-bar
                    className="h-full rounded-full bar-brand origin-left"
                    style={{ width: `${Math.max(0, Math.min(100, rawScore))}%` }}
                  />
                )}
              </div>
            </div>
          );
        })}
      </dl>
    </section>
  );
};

export default DimensionBreakdown;
