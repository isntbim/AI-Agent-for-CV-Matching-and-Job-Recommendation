// Expandable explanation strip showing the hybrid_qwen_v1 logistic fit formula and cut-offs.
import React, { useState } from 'react';
import { ChevronDownIcon, ChevronUpIcon } from '@heroicons/react/24/outline';

// Exact weights and cut-offs from configs/hybrid_qwen_v1.json and scripts/ats_service.py.
const FIT_FORMULA_INTERCEPT = '-10.958603';
const FIT_FORMULA_FEATURES: {
  name: string;
  weight: string;
  detail: string;
}[] = [
  { name: 'skills', weight: '1.758144', detail: 'V3.1 skills / 100' },
  { name: 'title', weight: '0.137788', detail: 'V3.1 title / 100' },
  { name: 'experience', weight: '0.15821', detail: 'V3.1 experience / 100' },
  { name: 'education', weight: '-0.095872', detail: 'V3.1 education / 100' },
  { name: 'industry', weight: '0.83903', detail: 'V3.1 industry / 100' },
  {
    name: 'text_cos',
    weight: '12.967617',
    detail: 'Qwen3-Embedding-4B text cosine',
  },
  {
    name: 'title_cos',
    weight: '4.369925',
    detail: 'Qwen3-Embedding-4B title cosine',
  },
  { name: 'tfidf_cos', weight: '7.043981', detail: 'Corpus TF-IDF cosine' },
];

const FitFormulaStrip: React.FC = () => {
  const [showFormula, setShowFormula] = useState(false);

  return (
    <div className="pt-3.5 border-t border-hairline space-y-3">
      <div className="flex items-center">
        <button
          type="button"
          onClick={() => setShowFormula((prev) => !prev)}
          aria-expanded={showFormula}
          className="inline-flex items-center gap-1.5 min-h-[44px] px-1 text-[14px] font-medium text-ink hover:text-accent-text transition-colors"
        >
          <span>
            {showFormula
              ? 'Hide how the match score is calculated'
              : 'How the match score is calculated'}
          </span>
          {showFormula ? (
            <ChevronUpIcon className="w-4 h-4 text-muted" aria-hidden="true" />
          ) : (
            <ChevronDownIcon className="w-4 h-4 text-muted" aria-hidden="true" />
          )}
        </button>
      </div>

      {showFormula && (
        <div className="rounded-panel bg-ground border border-hairline p-4 space-y-3 text-[13px] text-body">
          <div className="space-y-1">
            <p className="font-mono text-ink tabular-nums">
              fit = 100 / (1 + exp(-logit)), &nbsp;logit ={' '}
              {FIT_FORMULA_INTERCEPT} + Σ(weight × feature)
            </p>
            <p className="text-muted leading-relaxed">
              Verdict cut-offs (<span className="font-mono">grade_cutoffs</span>{' '}
              <span className="font-mono tabular-nums">-0.754985</span> and{' '}
              <span className="font-mono tabular-nums">1.828859</span>):{' '}
              <span className="text-ink">No Fit</span> below{' '}
              <span className="font-mono tabular-nums">32.0</span>,{' '}
              <span className="text-ink">Potential Fit</span> from{' '}
              <span className="font-mono tabular-nums">32.0</span> to{' '}
              <span className="font-mono tabular-nums">86.1</span>,{' '}
              <span className="text-ink">Good Fit</span> at{' '}
              <span className="font-mono tabular-nums">86.2+</span>.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
            {FIT_FORMULA_FEATURES.map((feat) => (
              <div
                key={feat.name}
                className="rounded-ctrl bg-card border border-hairline px-3 py-2 space-y-0.5 min-w-0"
              >
                <div className="flex items-center justify-between gap-2 font-mono text-[12px] tabular-nums">
                  <span className="text-ink font-medium">{feat.name}</span>
                  <span className="text-muted">{feat.weight}</span>
                </div>
                <p className="text-[12px] text-muted leading-snug">
                  {feat.detail}
                </p>
              </div>
            ))}
          </div>

          <p className="text-[12px] text-muted leading-relaxed">
            The 7-dimension <span className="font-mono">rule_score</span>{' '}
            (Skills 30, Title 20, Experience 15, Education 10, Industry 10,
            Location 8, Salary 7) is shown beside each match as the Requirements
            score. It does not set the order or the verdict; the Match score
            (the fit above) does.
          </p>
        </div>
      )}
    </div>
  );
};

export default FitFormulaStrip;
