// Section B of the recruiter page: list, select, edit, and delete saved recruiter jobs.
import React from 'react';
import { PencilSquareIcon, TrashIcon } from '@heroicons/react/24/outline';
import { DIMENSION_LABELS } from '../../hooks/useJobWeights';
import {
  SavedJdSummary,
  SCORE_DIMENSIONS,
  ScoreDimension,
  todayIsoDate,
} from '../../services/api';

function formatWindow(from: string | null, until: string | null): string {
  if (from && until) return `Hiring ${from} to ${until}`;
  if (until) return `Hiring until ${until}`;
  return from ? `Hiring from ${from}` : '';
}

function formatTimestamp(iso: string): string {
  if (!iso) return '';
  return iso.replace('T', ' ').slice(0, 16);
}

export function formatTopWeights(weights: Record<ScoreDimension, number>): string {
  return SCORE_DIMENSIONS.map((dim) => ({
    dim,
    pct: Math.round((weights?.[dim] ?? 0) * 100),
  }))
    .filter((item) => item.pct > 0)
    .sort((a, b) => b.pct - a.pct)
    .slice(0, 3)
    .map((item) => `${DIMENSION_LABELS[item.dim]} ${item.pct}%`)
    .join(', ');
}

interface SavedJobsListProps {
  jobs: SavedJdSummary[];
  isLoading: boolean;
  error: string | null;
  selectedId: number | null;
  onSelect: (id: number) => void;
  onEdit: (jd: SavedJdSummary) => void;
  onDelete: (jd: SavedJdSummary) => void;
  deletingId: number | null;
  busy: boolean;
}

const SavedJobsList: React.FC<SavedJobsListProps> = ({
  jobs,
  isLoading,
  error,
  selectedId,
  onSelect,
  onEdit,
  onDelete,
  deletingId,
  busy,
}) => (
  <section
    aria-labelledby="my-jobs-heading"
    className="bento-card p-5 sm:p-6 space-y-4"
  >
    <div className="space-y-1">
      <div className="flex items-center justify-between gap-2">
        <h2
          id="my-jobs-heading"
          className="text-[17px] font-semibold text-ink"
        >
          My jobs
        </h2>
        <span className="font-mono text-[12px] text-muted tabular-nums">
          {jobs.length} saved
        </span>
      </div>
      <p className="text-[13px] text-muted leading-relaxed">
        Saved in this demo&apos;s database; no accounts, so everyone sees the
        same list.
      </p>
    </div>

    {error && (
      <p role="alert" className="text-[13px] text-bad leading-snug">
        {error}
      </p>
    )}

    {isLoading ? (
      <p className="text-[14px] text-muted">Loading saved jobs…</p>
    ) : jobs.length === 0 ? (
      <p className="text-[14px] text-muted leading-relaxed">
        No saved jobs yet. Post a job above to start scoring CVs.
      </p>
    ) : (
      <ul className="divide-y divide-[var(--line)] -mx-2">
        {jobs.map((jd) => {
          const isSelected = jd.id === selectedId;
          const topWeights = formatTopWeights(jd.weights);
          const hiringWindow = formatWindow(jd.hiring_from, jd.hiring_until);
          const closed = jd.hiring_until !== null && jd.hiring_until < todayIsoDate();
          return (
            <li
              key={jd.id}
              className={`flex items-start gap-2 rounded-[8px] px-2 py-2.5 transition-colors ${
                isSelected ? 'bg-accent-soft' : 'hover:bg-surface'
              }`}
            >
              <button
                type="button"
                aria-pressed={isSelected}
                disabled={busy}
                onClick={() => onSelect(jd.id)}
                className="flex-1 min-w-0 text-left py-1 disabled:opacity-55"
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-[15px] font-medium text-ink truncate">
                    {jd.title}
                  </span>
                  {jd.created && (
                    <span className="font-mono text-[12px] text-muted shrink-0 tabular-nums">
                      {formatTimestamp(jd.created)}
                    </span>
                  )}
                </div>
                {topWeights && (
                  <p className="text-[12.5px] text-muted mt-0.5 truncate">
                    Top weights: {topWeights}
                  </p>
                )}
                {hiringWindow && (
                  <p className="text-[12.5px] text-muted mt-0.5 font-mono tabular-nums">
                    {hiringWindow}
                    {closed && (
                      <span className="ml-2 rounded-[4px] border border-hairline px-1.5 py-px font-sans text-[11.5px] font-medium text-ink">
                        Closed
                      </span>
                    )}
                  </p>
                )}
              </button>
              <button
                type="button"
                disabled={busy}
                aria-label={`Edit ${jd.title}`}
                title={`Edit ${jd.title}`}
                onClick={() => onEdit(jd)}
                className="inline-flex items-center justify-center w-[40px] h-[40px] rounded-ctrl border border-transparent text-muted hover:text-ink hover:border-hairline hover:bg-surface transition-colors shrink-0 disabled:opacity-50"
              >
                <PencilSquareIcon className="w-4 h-4" aria-hidden="true" />
              </button>
              <button
                type="button"
                disabled={busy || deletingId === jd.id}
                aria-label={`Delete ${jd.title}`}
                title={`Delete ${jd.title}`}
                onClick={() => onDelete(jd)}
                className="inline-flex items-center justify-center w-[40px] h-[40px] rounded-ctrl border border-transparent text-muted hover:text-bad hover:border-bad-line hover:bg-bad-bg transition-colors shrink-0 disabled:opacity-50"
              >
                <TrashIcon className="w-4 h-4" aria-hidden="true" />
              </button>
            </li>
          );
        })}
      </ul>
    )}
  </section>
);

export default SavedJobsList;
