// Calm expandable notice listing prompt-injection lines stripped before extraction.
import React, { useState, useEffect } from 'react';
import { ChevronDownIcon, ChevronUpIcon } from '@heroicons/react/24/outline';
import { InjectionFinding } from '../../services/api';

const INJECTION_KIND_LABELS: Record<string, string> = {
  override: 'instruction override',
  fake_system_message: 'system prompt markup',
  addresses_the_model: 'direct message to the AI',
  rating_order: 'score instruction',
  json_injection: 'injected JSON field',
};

function formatRemovedSummary(items: InjectionFinding[]): string {
  const total = items.length;
  const cvCount = items.filter((item) => item.source === 'cv').length;
  const jdCount = items.filter((item) => item.source === 'jd').length;
  const lineWord = total === 1 ? '1 line was' : `${total} lines were`;

  if (cvCount > 0 && jdCount > 0) {
    return `${lineWord} removed before scoring (${cvCount} from your CV, ${jdCount} from the job description).`;
  }
  if (jdCount > 0) {
    return `${lineWord} removed from the job description before scoring.`;
  }
  return `${lineWord} removed from your CV before scoring.`;
}

interface InjectionNoticeProps {
  items: InjectionFinding[];
}

const InjectionNotice: React.FC<InjectionNoticeProps> = ({ items }) => {
  const [showRemoved, setShowRemoved] = useState(false);

  useEffect(() => {
    setShowRemoved(false);
  }, [items]);

  if (items.length === 0) {
    return null;
  }

  return (
    <section
      data-result-card
      aria-label="Removed document lines"
      className="rounded-panel bg-surface border border-hairline-strong p-4 sm:p-5 space-y-3"
    >
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="space-y-1 min-w-0">
          <p className="text-[14px] font-medium text-ink">
            {formatRemovedSummary(items)}
          </p>
          <p className="text-[13px] text-muted leading-relaxed">
            Lines that look like instructions to the AI are left out before
            extraction so they do not affect the match.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowRemoved((prev) => !prev)}
          aria-expanded={showRemoved}
          className="inline-flex items-center gap-1.5 min-h-[44px] px-3 rounded-ctrl border border-hairline-strong bg-card text-[13px] font-medium text-ink hover:bg-ground transition-colors shrink-0 self-start sm:self-auto"
        >
          <span>
            {showRemoved ? 'Hide removed text' : 'Show removed text'}
          </span>
          {showRemoved ? (
            <ChevronUpIcon className="w-4 h-4 text-muted" aria-hidden="true" />
          ) : (
            <ChevronDownIcon className="w-4 h-4 text-muted" aria-hidden="true" />
          )}
        </button>
      </div>

      {showRemoved && (
        <ul className="space-y-2 pt-1">
          {items.map((item, idx) => (
            <li
              key={`${item.source}-${item.line}-${idx}`}
              className="rounded-ctrl bg-card border border-hairline p-3 space-y-1.5"
            >
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[12px] font-mono text-muted">
                <span className="text-ink font-medium">
                  {item.source === 'jd' ? 'Job description' : 'CV'}
                </span>
                <span aria-hidden="true">·</span>
                <span className="tabular-nums">line {item.line}</span>
                <span aria-hidden="true">·</span>
                <span>
                  {INJECTION_KIND_LABELS[item.kind] ??
                    item.kind.replace(/_/g, ' ')}
                </span>
              </div>
              <pre className="text-[13px] leading-relaxed text-body font-mono whitespace-pre-wrap [overflow-wrap:anywhere] break-words m-0">
                {item.text}
              </pre>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
};

export default InjectionNotice;
