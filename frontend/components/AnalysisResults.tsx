import React, { useState, useEffect, useRef, useId } from 'react';
import toast from 'react-hot-toast';
import {
  CheckCircleIcon,
  ExclamationTriangleIcon,
  XCircleIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  DocumentTextIcon,
  ArrowPathIcon,
  ChatBubbleBottomCenterTextIcon,
  HandThumbUpIcon,
  HandThumbDownIcon,
} from '@heroicons/react/24/outline';
import {
  DIMENSION_WEIGHTS,
  FitGrade,
  InjectionFinding,
  JobMatch,
  MatchResponse,
  SavedFeedback,
  SCORE_DIMENSIONS,
  ScoreDimension,
  parseUnscoredDimensions,
  submitFeedback,
} from '../services/api';
import {
  gsap,
  MOTION_QUERIES,
  ScrollTrigger,
  useGSAP,
} from '../utils/gsap';

interface AnalysisResultsProps {
  result: MatchResponse;
  onNewAnalysis?: () => void;
  onFeedbackSaved?: () => void;
}

const DIMENSION_LABELS: Record<ScoreDimension, string> = {
  skills: 'Skills',
  title: 'Title',
  experience: 'Experience',
  education: 'Education',
  industry: 'Industry',
  location: 'Location',
  salary: 'Salary',
};

const INJECTION_KIND_LABELS: Record<string, string> = {
  override: 'instruction override',
  fake_system_message: 'system prompt markup',
  addresses_the_model: 'direct message to the AI',
  rating_order: 'score instruction',
  json_injection: 'injected JSON field',
};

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

interface RadarChartProps {
  scores: Record<ScoreDimension, number>;
  unscored: Set<ScoreDimension>;
}

const SevenAxisRadar: React.FC<RadarChartProps> = ({ scores, unscored }) => {
  const radarWrapRef = useRef<HTMLDivElement | null>(null);
  const rawId = useId();
  const polyGradId = `radar-fill-${rawId.replace(/:/g, '')}`;

  const cx = 140;
  const cy = 122;
  const maxR = 68;
  const levels = [0.25, 0.5, 0.75, 1.0];
  const n = SCORE_DIMENSIONS.length;

  const angleForIndex = (i: number) => -Math.PI / 2 + (2 * Math.PI * i) / n;

  const pointAt = (i: number, ratio: number) => {
    const a = angleForIndex(i);
    return {
      x: cx + maxR * ratio * Math.cos(a),
      y: cy + maxR * ratio * Math.sin(a),
    };
  };

  const polygonPoints = SCORE_DIMENSIONS.map((dim, i) => {
    const isUnscored = unscored.has(dim);
    const ratio = isUnscored
      ? 0.35
      : Math.max(0.06, Math.min(1, (scores[dim] ?? 0) / 100));
    const pt = pointAt(i, ratio);
    return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
  }).join(' ');

  useGSAP(
    () => {
      if (!radarWrapRef.current) return;
      const mm = gsap.matchMedia();
      mm.add(
        MOTION_QUERIES,
        (context) => {
          if (!context.conditions?.canAnimate) return;
          gsap.from('[data-radar-poly]', {
            scale: 0.42,
            opacity: 0,
            svgOrigin: '140 122',
            duration: 0.58,
            ease: 'power3.out',
            clearProps: 'opacity',
          });
        },
        radarWrapRef
      );
      return () => mm.revert();
    },
    { scope: radarWrapRef }
  );

  return (
    <div ref={radarWrapRef} className="w-full max-w-[276px] mx-auto pt-1">
      <svg
        viewBox="0 0 280 244"
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label="Seven-dimension rule score radar chart"
      >
        <defs>
          <linearGradient id={polyGradId} x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="var(--ring-stop-1)" />
            <stop offset="100%" stopColor="var(--ring-stop-3)" />
          </linearGradient>
        </defs>

        {levels.map((lvl) => {
          const ringPts = SCORE_DIMENSIONS.map((_, i) => {
            const pt = pointAt(i, lvl);
            return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
          }).join(' ');
          return (
            <polygon
              key={lvl}
              points={ringPts}
              fill="none"
              stroke="var(--line)"
              strokeWidth="1"
            />
          );
        })}

        {SCORE_DIMENSIONS.map((dim, i) => {
          const outer = pointAt(i, 1);
          const isUnscored = unscored.has(dim);
          return (
            <line
              key={dim}
              x1={cx}
              y1={cy}
              x2={outer.x}
              y2={outer.y}
              stroke="var(--line-strong)"
              strokeWidth={isUnscored ? '1' : '1.25'}
              strokeDasharray={isUnscored ? '4 4' : undefined}
            />
          );
        })}

        <polygon
          data-radar-poly
          points={polygonPoints}
          fill={`url(#${polyGradId})`}
          fillOpacity="0.22"
          stroke="var(--accent)"
          strokeWidth="2"
        />

        {SCORE_DIMENSIONS.map((dim, i) => {
          const isUnscored = unscored.has(dim);
          const ratio = isUnscored
            ? 0.35
            : Math.max(0.06, Math.min(1, (scores[dim] ?? 0) / 100));
          const dot = pointAt(i, ratio);
          const labelPt = pointAt(i, 1.25);
          const a = angleForIndex(i);
          const cos = Math.cos(a);
          const textAnchor =
            cos > 0.25 ? 'start' : cos < -0.25 ? 'end' : 'middle';

          return (
            <g key={dim}>
              <circle
                cx={dot.x}
                cy={dot.y}
                r={isUnscored ? 3.5 : 4.25}
                fill={isUnscored ? 'var(--card)' : 'var(--accent)'}
                stroke={isUnscored ? 'var(--muted)' : 'var(--card)'}
                strokeWidth="1.75"
              />
              <text
                x={labelPt.x}
                y={labelPt.y}
                textAnchor={textAnchor}
                dominantBaseline="middle"
                fill={isUnscored ? 'var(--muted)' : 'var(--ink)'}
                style={{
                  fontSize: '11px',
                  fontWeight: isUnscored ? 400 : 500,
                  fontStyle: isUnscored ? 'italic' : 'normal',
                }}
              >
                {DIMENSION_LABELS[dim]}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

interface JobMatchCardProps {
  match: JobMatch;
  rank: number;
  runId?: number;
  initialFeedback?: SavedFeedback;
  onFeedbackSaved?: () => void;
  weights?: Record<ScoreDimension, number>;
}

const JobMatchCard: React.FC<JobMatchCardProps> = ({
  match,
  rank,
  runId,
  initialFeedback,
  onFeedbackSaved,
  weights,
}) => {
  const [showRadar, setShowRadar] = useState(rank === 1);
  const [showJobText, setShowJobText] = useState(false);
  const [showEvidence, setShowEvidence] = useState(false);

  const [vote, setVote] = useState<1 | -1 | null>(
    initialFeedback?.vote ?? null
  );
  const [overrideGrade, setOverrideGrade] = useState<FitGrade | ''>(
    initialFeedback?.grade ?? ''
  );
  const [isSavingFeedback, setIsSavingFeedback] = useState(false);
  const [feedbackSavedFlag, setFeedbackSavedFlag] = useState(
    Boolean(initialFeedback)
  );

  useEffect(() => {
    setVote(initialFeedback?.vote ?? null);
    setOverrideGrade(initialFeedback?.grade ?? '');
    setFeedbackSavedFlag(Boolean(initialFeedback));
  }, [initialFeedback, runId, match.jd]);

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

  const persistFeedback = async (
    nextVote: 1 | -1,
    nextGrade: FitGrade | ''
  ) => {
    if (typeof runId !== 'number') return;
    setIsSavingFeedback(true);
    try {
      await submitFeedback({
        run_id: runId,
        jd: match.jd,
        vote: nextVote,
        grade: nextGrade || null,
      });
      setVote(nextVote);
      setOverrideGrade(nextGrade);
      setFeedbackSavedFlag(true);
      onFeedbackSaved?.();
    } catch (err) {
      toast.error(
        err instanceof Error ? err.message : 'Could not save feedback.'
      );
    } finally {
      setIsSavingFeedback(false);
    }
  };

  const handleVoteClick = (clickedVote: 1 | -1) => {
    let nextGrade = overrideGrade;
    if (clickedVote === 1 && nextGrade && nextGrade !== match.grade) {
      nextGrade = '';
    }
    if (clickedVote === -1 && nextGrade && nextGrade === match.grade) {
      nextGrade = '';
    }
    void persistFeedback(clickedVote, nextGrade);
  };

  const handleGradeChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const selected = e.target.value as FitGrade | '';
    if (!selected) {
      if (vote !== null) {
        void persistFeedback(vote, '');
      } else {
        setOverrideGrade('');
      }
      return;
    }
    const impliedVote: 1 | -1 = selected === match.grade ? 1 : -1;
    void persistFeedback(impliedVote, selected);
  };

  const selectId = `verdict-${runId ?? 'live'}-${match.jd}-${rank}`;
  const isPastedJob = match.jd === 'pasted';

  const verdictText = match.grade.replace(' Fit', ' fit');
  const verdictTone =
    match.grade === 'Good Fit' ? 'text-good' : match.grade === 'Potential Fit' ? 'text-pot' : 'text-bad';
  const verdictBar =
    match.grade === 'Good Fit' ? 'bg-[var(--good)]' : match.grade === 'Potential Fit' ? 'bg-[var(--pot)]' : 'bg-[var(--bad)]';
  const quietBtn =
    'inline-flex items-center gap-2 min-h-[44px] px-1 text-[14px] font-medium text-ink hover:text-accent-text transition-colors';
  const voteBtn = (active: boolean, tone: 'good' | 'bad') =>
    `inline-flex items-center gap-1.5 min-h-[44px] px-3.5 rounded-[10px] border text-[14px] font-medium transition-colors disabled:opacity-50 ${
      active
        ? tone === 'good'
          ? 'bg-good-bg text-good border-good-line'
          : 'bg-bad-bg text-bad border-bad-line'
        : 'text-ink border-hairline-strong hover:border-ink'
    }`;
  const fitRounded = Math.round(Math.max(0, Math.min(100, match.fit)));
  const getDimensionWeight = (dim: ScoreDimension): number => {
    const custom = weights?.[dim];
    return typeof custom === 'number' && Number.isFinite(custom)
      ? Math.round(custom * 100)
      : DIMENSION_WEIGHTS[dim];
  };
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
            {isPastedJob ? 'Your pasted job.' : `Job ${match.jd}, position ${match.retrieval_rank} in the search.`}
          </p>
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

        <section className="space-y-4 min-w-0 border-t border-hairline pt-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h4 className="text-[15px] font-semibold text-ink">Seven checks</h4>
              <p className="text-[13px] text-muted leading-snug mt-0.5">Each out of 100. They explain the fit; they do not set it.</p>
            </div>
            <button
              type="button"
              onClick={() => setShowRadar((prev) => !prev)}
              aria-expanded={showRadar}
              className="inline-flex items-center gap-1 min-h-[44px] px-1 text-[13px] font-medium text-muted hover:text-ink transition-colors shrink-0"
            >
              <span>{showRadar ? 'Hide chart' : 'Show chart'}</span>
              {showRadar ? <ChevronUpIcon className="w-4 h-4" aria-hidden="true" /> : <ChevronDownIcon className="w-4 h-4" aria-hidden="true" />}
            </button>
          </div>

          {showRadar && (
            <div className="max-w-[360px]">
              <SevenAxisRadar scores={match.scores} unscored={unscored} />
            </div>
          )}

          <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-10 gap-y-3.5">
            {SCORE_DIMENSIONS.map((dim) => {
              const isUnscored = unscored.has(dim);
              const rawScore = match.scores[dim] ?? 0;
              return (
                <div key={dim} className="space-y-1.5">
                  <div className="flex items-baseline justify-between gap-2 text-[14px]">
                    <dt className={isUnscored ? 'text-muted' : 'text-ink font-medium'}>
                      {DIMENSION_LABELS[dim]} <span className="text-[12px] text-muted font-normal">weight {getDimensionWeight(dim)}</span>
                    </dt>
                    <dd className={`tabular-nums ${isUnscored ? 'text-[13px] text-muted' : 'text-ink font-medium'}`}>
                      {isUnscored ? 'not scored' : Math.round(rawScore)}
                    </dd>
                  </div>
                  <div className="w-full h-1.5 rounded-full bg-surface overflow-hidden">
                    {isUnscored ? (
                      <div className="w-full h-full border-t border-dashed border-hairline-strong" />
                    ) : (
                      <div data-score-bar className="h-full rounded-full bar-brand origin-left" style={{ width: `${Math.max(0, Math.min(100, rawScore))}%` }} />
                    )}
                  </div>
                </div>
              );
            })}
          </dl>
        </section>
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
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" disabled={isSavingFeedback} onClick={() => handleVoteClick(1)} aria-pressed={vote === 1} className={voteBtn(vote === 1, 'good')}>
              <HandThumbUpIcon className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Good match</span>
            </button>
            <button type="button" disabled={isSavingFeedback} onClick={() => handleVoteClick(-1)} aria-pressed={vote === -1} className={voteBtn(vote === -1, 'bad')}>
              <HandThumbDownIcon className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Bad match</span>
            </button>
            <label htmlFor={selectId} className="sr-only">
              Your verdict
            </label>
            <select
              id={selectId}
              value={overrideGrade}
              disabled={isSavingFeedback}
              onChange={handleGradeChange}
              className="min-h-[44px] px-3 rounded-[10px] border border-hairline-strong bg-card text-[14px] text-ink disabled:opacity-50"
            >
              <option value="">Your verdict</option>
              <option value="Good Fit">Good Fit</option>
              <option value="Potential Fit">Potential Fit</option>
              <option value="No Fit">No Fit</option>
            </select>
            {feedbackSavedFlag && (
              <span role="status" className="text-[13px] font-medium text-good px-1">
                Saved
              </span>
            )}
          </div>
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

const AnalysisResults: React.FC<AnalysisResultsProps> = ({
  result,
  onNewAnalysis,
  onFeedbackSaved,
}) => {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [showRemoved, setShowRemoved] = useState(false);
  const [showFormula, setShowFormula] = useState(false);
  const matches = result.matches || [];
  const removedLines = result.injection_removed ?? [];
  const skippedCount = result.skipped ? Object.keys(result.skipped).length : 0;
  const isPastedRun =
    !result.retrieved && matches.some((m) => m.jd === 'pasted');

  useEffect(() => {
    setShowRemoved(false);
  }, [result]);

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
        <div className="pt-3.5 border-t border-hairline space-y-3">
          <div className="flex items-center">
            <button
              type="button"
              onClick={() => setShowFormula((prev) => !prev)}
              aria-expanded={showFormula}
              className="inline-flex items-center gap-1.5 min-h-[44px] px-1 text-[14px] font-medium text-ink hover:text-accent-text transition-colors"
            >
              <span>{showFormula ? 'Hide how the match score is calculated' : 'How the match score is calculated'}</span>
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
                Location 8, Salary 7) is shown beside each match as the
                Requirements score. It does not set the order or the verdict;
                the Match score (the fit above) does.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Calm Notice When Injection Guard Removed Lines */}
      {removedLines.length > 0 && (
        <section
          data-result-card
          aria-label="Removed document lines"
          className="rounded-panel bg-surface border border-hairline-strong p-4 sm:p-5 space-y-3"
        >
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="space-y-1 min-w-0">
              <p className="text-[14px] font-medium text-ink">
                {formatRemovedSummary(removedLines)}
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
              {removedLines.map((item, idx) => (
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
      )}

      {/* Ranked Job Cards */}
      {matches.length === 0 ? (
        <div
          data-result-card
          className="bento-card p-8 text-center space-y-2"
        >
          <p className="text-[17px] font-medium text-ink">
            No matching jobs were returned for this CV.
          </p>
          <p className="text-[15px] text-muted">
            Upload a fuller CV or increase the number of returned jobs.
          </p>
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
            />
          ))}
        </div>
      )}
    </div>
  );
};

export default AnalysisResults;
