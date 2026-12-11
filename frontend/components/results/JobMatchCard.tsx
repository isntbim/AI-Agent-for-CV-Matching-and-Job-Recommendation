// Ranked job match card showing fit and requirements scores, explanation, skills, checks, quotes, and feedback.
import React, { useState } from 'react';
import {
  CheckCircleIcon,
  ExclamationTriangleIcon,
  XCircleIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  DocumentTextIcon,
  ChatBubbleBottomCenterTextIcon,
} from '@heroicons/react/24/outline';
import {
  DIMENSION_WEIGHTS,
  FitGrade,
  JobMatch,
  SavedFeedback,
  SCORE_DIMENSIONS,
  ScoreDimension,
  parseUnscoredDimensions,
} from '../../services/api';
import DimensionBreakdown from './DimensionBreakdown';
import MatchFeedback from './MatchFeedback';

function getGradeMeta(grade: FitGrade) {
  switch (grade) {
    case 'Good Fit':
      return {
        badgeClass: 'bg-good-bg text-good border-good-line',
        Icon: CheckCircleIcon,
      };
    case 'Potential Fit':
      return {
        badgeClass: 'bg-pot-bg text-pot border-pot-line',
        Icon: ExclamationTriangleIcon,
      };
    case 'No Fit':
    default:
      return {
        badgeClass: 'bg-bad-bg text-bad border-bad-line',
        Icon: XCircleIcon,
      };
  }
}

export interface JobMatchCardProps {
  match: JobMatch;
  rank: number;
  runId?: number;
  initialFeedback?: SavedFeedback;
  onFeedbackSaved?: () => void;
  weights?: Record<ScoreDimension, number>;
  /** the run's "experience up to" date: a job whose open-until date is earlier counts as closed */
  asOf?: string;
}

const JobMatchCard: React.FC<JobMatchCardProps> = ({
  match,
  rank,
  runId,
  initialFeedback,
  onFeedbackSaved,
  weights,
  asOf,
}) => {
  const [showJobText, setShowJobText] = useState(false);
  const [showEvidence, setShowEvidence] = useState(false);

  const unscored = parseUnscoredDimensions(match.explanation || []);
  const { Icon: GradeIcon } = getGradeMeta(match.grade);

  const explanationBullets =
    match.explanation && match.explanation.length > 1
      ? match.explanation.slice(1)
      : match.explanation || [];

  const evidenceEntries = Object.entries(match.evidence || {}).filter(
    ([, quotes]) => Array.isArray(quotes) && quotes.length > 0
  );

  const hasAnySkills =
    (match.matched_skills && match.matched_skills.length > 0) ||
    (match.missing_skills && match.missing_skills.length > 0);

  const isPastedJob = match.jd === 'pasted';
  const verdictText = match.grade.replace(' Fit', ' fit');
  const verdictTone =
    match.grade === 'Good Fit'
      ? 'text-good'
      : match.grade === 'Potential Fit'
        ? 'text-pot'
        : 'text-bad';
  const verdictBar =
    match.grade === 'Good Fit'
      ? 'bg-[var(--good)]'
      : match.grade === 'Potential Fit'
        ? 'bg-[var(--pot)]'
        : 'bg-[var(--bad)]';
  const quietBtn =
    'inline-flex items-center gap-2 min-h-[44px] px-1 text-[14px] font-medium text-ink hover:text-accent-text transition-colors';
  const fitRounded = Math.round(Math.max(0, Math.min(100, match.fit)));
  const hasCustomWeights = Boolean(
    weights &&
      SCORE_DIMENSIONS.some(
        (dim) =>
          typeof weights[dim] === 'number' &&
          Math.abs(weights[dim] * 100 - DIMENSION_WEIGHTS[dim]) > 0.05
      )
  );

  return (
    <article data-result-card className="bento-card p-6 sm:p-8 space-y-7">
      <header className="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-5 sm:gap-6">
        <div className="min-w-0 space-y-2">
          <h3 className="text-[21px] sm:text-[24px] leading-[1.22] font-semibold text-ink [overflow-wrap:anywhere] break-words">
            <span className="text-muted font-medium tabular-nums mr-2.5">{rank}</span>
            {match.title || (isPastedJob ? 'Your pasted job' : 'Untitled job posting')}
          </h3>
          <p className={`text-[15px] font-semibold ${verdictTone}`}>
            <GradeIcon className="w-4 h-4 inline -mt-0.5 mr-1.5" aria-hidden="true" />
            {verdictText}
          </p>
          <p className="text-[13px] text-muted tabular-nums">
            {isPastedJob ? (
              'Your pasted job.'
            ) : (
              <>
                Job ID{' '}
                <span className="font-mono font-semibold text-ink rounded-[4px] border border-hairline px-1.5 py-px select-all">
                  {match.jd}
                </span>
                , position {match.retrieval_rank} in the search.
              </>
            )}
          </p>
          {match.open_until && (
            <p className="text-[13px] text-muted tabular-nums">
              {asOf && match.open_until < asOf
                ? `Hiring closed on ${match.open_until}.`
                : `Open until ${match.open_until}.`}
            </p>
          )}
        </div>
        {/* two numbers, same weight: the match score ranks the jobs and sets the verdict; the requirements score is the
            7-check rule score (how much of the job's checklist the CV shows) */}
        <div className="grid grid-cols-2 gap-6 shrink-0 sm:text-right">
          <div aria-label={`Match score ${match.fit.toFixed(1)} out of 100`}>
            <p className="text-[13px] font-medium text-muted mb-1.5" title="From the ranking model: sets the order of the jobs and the verdict">
              Match score
            </p>
            <p className="text-[36px] sm:text-[42px] leading-none font-semibold text-ink tabular-nums">
              <span data-fit-number data-target-fit={fitRounded}>{fitRounded}</span>
              <span className="text-[15px] text-muted font-medium">/100</span>
            </p>
            <div className="mt-3 w-[104px] h-1.5 rounded-full bg-surface overflow-hidden sm:ml-auto">
              <div data-score-bar className={`h-full rounded-full origin-left ${verdictBar}`} style={{ width: `${fitRounded}%` }} />
            </div>
          </div>
          <div aria-label={`Requirements score ${match.rule_score.toFixed(1)} out of 100`}>
            <p className="text-[13px] font-medium text-muted mb-1.5" title="The seven rule checks below (skills, title, experience, education, industry, location, salary), weighted">
              {hasCustomWeights
                ? 'Requirements score (recruiter weights)'
                : 'Requirements score'}
            </p>
            <p className="text-[36px] sm:text-[42px] leading-none font-semibold text-ink tabular-nums">
              {Math.round(match.rule_score)}
              <span className="text-[15px] text-muted font-medium">/100</span>
            </p>
            <div className="mt-3 w-[104px] h-1.5 rounded-full bg-surface overflow-hidden sm:ml-auto">
              <div data-score-bar className="h-full rounded-full bar-brand origin-left" style={{ width: `${Math.max(0, Math.min(100, match.rule_score))}%` }} />
            </div>
          </div>
        </div>
      </header>

      <div className="space-y-7">
        <div className="space-y-6 min-w-0 max-w-[76ch]">
          {(match.summary || explanationBullets.length > 0) && (
            <section className="space-y-3">
              <h4 className="text-[15px] font-semibold text-ink">Why this job matched</h4>
              {match.summary && (
                <>
                  <p className="text-[16px] leading-[1.7] text-ink [overflow-wrap:anywhere] break-words">{match.summary}</p>
                  <p className="text-[12.5px] text-muted">
                    {match.summary_source === 'o5'
                      ? 'Written by the explanation model and checked against the scores.'
                      : 'Standard summary: the text from the explanation model did not pass the fact check.'}
                  </p>
                </>
              )}
              <ul className="space-y-1.5 text-[14px] text-body leading-relaxed">
                {explanationBullets.map((line, idx) => {
                  const isNotScoredLine = line.startsWith('Not scored');
                  return (
                    <li key={idx} className={`flex items-start gap-2.5 ${isNotScoredLine ? 'text-[13px] text-muted' : ''}`}>
                      <span aria-hidden="true" className="mt-[11px] w-2.5 h-px bg-current shrink-0 opacity-60" />
                      <span className="[overflow-wrap:anywhere] break-words">{line}</span>
                    </li>
                  );
                })}
              </ul>
            </section>
          )}

          <section className="space-y-2 border-t border-hairline pt-5">
            <h4 className="text-[15px] font-semibold text-ink">Skills</h4>
            {!hasAnySkills ? (
              <p className="text-[14px] text-muted">No skill overlap was recorded for this posting.</p>
            ) : (
              <>
                <p className="text-[15px] leading-[1.65] [overflow-wrap:anywhere]">
                  <span className="text-ink font-medium">Found in your CV ({match.matched_skills.length}):</span>{' '}
                  {match.matched_skills.length > 0 ? match.matched_skills.join(', ') : 'none listed'}
                </p>
                <p className="text-[15px] leading-[1.65] [overflow-wrap:anywhere]">
                  <span className="text-ink font-medium">Not found ({match.missing_skills.length}):</span>{' '}
                  {match.missing_skills.length > 0
                    ? match.missing_skills.map((skill, idx) => (
                        <React.Fragment key={idx}>
                          <span className="underline decoration-[var(--bad)] decoration-dashed underline-offset-[3px]">{skill}</span>
                          {idx < match.missing_skills.length - 1 ? ', ' : ''}
                        </React.Fragment>
                      ))
                    : 'nothing required is missing'}
                </p>
              </>
            )}
          </section>
        </div>

        <DimensionBreakdown
          scores={match.scores}
          unscored={unscored}
          weights={weights}
          defaultOpen={rank === 1}
        />
      </div>

      <div className="pt-5 border-t border-hairline flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-1">
          {evidenceEntries.length > 0 && (
            <button type="button" onClick={() => setShowEvidence((prev) => !prev)} aria-expanded={showEvidence} className={quietBtn}>
              <ChatBubbleBottomCenterTextIcon className="w-4 h-4 text-muted shrink-0" aria-hidden="true" />
              <span>{showEvidence ? 'Hide CV quotes' : `Show CV quotes (${evidenceEntries.length})`}</span>
              {showEvidence ? <ChevronUpIcon className="w-4 h-4 text-muted" aria-hidden="true" /> : <ChevronDownIcon className="w-4 h-4 text-muted" aria-hidden="true" />}
            </button>
          )}
          {match.job_text && (
            <button type="button" onClick={() => setShowJobText((prev) => !prev)} aria-expanded={showJobText} className={quietBtn}>
              <DocumentTextIcon className="w-4 h-4 text-muted shrink-0" aria-hidden="true" />
              <span>{showJobText ? 'Hide job posting' : 'Read job posting'}</span>
              {showJobText ? <ChevronUpIcon className="w-4 h-4 text-muted" aria-hidden="true" /> : <ChevronDownIcon className="w-4 h-4 text-muted" aria-hidden="true" />}
            </button>
          )}
        </div>

        {typeof runId === 'number' && (
          <MatchFeedback
            runId={runId}
            jd={match.jd}
            matchGrade={match.grade}
            rank={rank}
            initialFeedback={initialFeedback}
            onFeedbackSaved={onFeedbackSaved}
          />
        )}
      </div>

      {showEvidence && evidenceEntries.length > 0 && (
        <div className="rounded-[10px] bg-ground border border-hairline p-5 sm:p-6 space-y-4">
          <h5 className="text-[14px] font-semibold text-ink">Quoted from your CV and the job posting</h5>
          <dl className="space-y-3">
            {evidenceEntries.map(([dim, quotes]) => (
              <div key={dim} className="grid grid-cols-1 sm:grid-cols-[120px_1fr] gap-1 sm:gap-5">
                <dt className="text-[13px] text-muted capitalize pt-0.5">{dim}</dt>
                <dd className="doc-text text-[16px] leading-[1.6] space-y-1 [overflow-wrap:anywhere] break-words">
                  {quotes.map((q, qIdx) => (
                    <p key={qIdx}>
                      <span className="hl">{q.normalize('NFC')}</span>
                    </p>
                  ))}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {showJobText && match.job_text && (
        <div className="rounded-[10px] bg-ground border border-hairline p-5 sm:p-6 space-y-3">
          <h5 className="text-[14px] font-semibold text-ink">
            {isPastedJob ? 'Your pasted job description' : `Full job posting (${match.jd})`}
          </h5>
          <div className="doc-text text-[16px] leading-[1.65] max-h-96 overflow-y-auto whitespace-pre-wrap [overflow-wrap:anywhere] break-words pr-2">
            {match.job_text.normalize('NFC')}
          </div>
        </div>
      )}
    </article>
  );
};

export default JobMatchCard;
