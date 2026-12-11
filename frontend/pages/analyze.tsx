import React, { useState, useMemo, useRef } from 'react';
import Head from 'next/head';
import {
  ArrowRightIcon,
  ExclamationCircleIcon,
} from '@heroicons/react/24/outline';
import Header from '../components/Header';
import Footer from '../components/Footer';
import FileUpload from '../components/FileUpload';
import AnalysisResults from '../components/AnalysisResults';
import JdLinkField from '../components/JdLinkField';
import JdTextField, { measureJdText } from '../components/JdTextField';
import MatchProgress, { PIPELINE_STEPS } from '../components/MatchProgress';
import { useAnalysis } from '../hooks/useAnalysis';
import { PipelineStep, todayIsoDate } from '../services/api';
import { gsap, MOTION_QUERIES, useGSAP } from '../utils/gsap';

type InputMode = 'upload' | 'paste';

function formatRunTimestamp(iso: string): string {
  if (!iso) return '';
  return iso.replace('T', ' ').slice(0, 16);
}

const AnalyzePage: React.FC = () => {
  const [inputMode, setInputMode] = useState<InputMode>('upload');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedText, setPastedText] = useState('');
  const [pastedJd, setPastedJd] = useState('');
  const [isFetchingJd, setIsFetchingJd] = useState(false);
  const [linkResetKey, setLinkResetKey] = useState(0);
  const [linkStatusResetKey, setLinkStatusResetKey] = useState(0);
  const [topJobs, setTopJobs] = useState<number>(5);
  const [asOf, setAsOf] = useState<string>(() => todayIsoDate());
  const [includeClosed, setIncludeClosed] = useState(true);

  const pageRef = useRef<HTMLElement | null>(null);
  const jdCardRef = useRef<HTMLElement | null>(null);
  const jdModeBadgeRef = useRef<HTMLSpanElement | null>(null);

  const {
    isLoading,
    isLoadingHistoryRun,
    isPastedMode,
    elapsedSeconds,
    activeStep,
    completedSteps,
    streamTokens,
    streamTail,
    results,
    history,
    error,
    runMatch,
    loadRun,
    refreshHistory,
    reset,
  } = useAnalysis();

  const trimmedLength = pastedText.trim().length;
  const {
    normalized: normalizedJd,
    hasInput: hasJdInput,
    tooShort: jdTooShort,
    tooLong: jdTooLong,
  } = useMemo(() => measureJdText(pastedJd), [pastedJd]);
  const isJdValid = !hasJdInput || (!jdTooShort && !jdTooLong);
  const isSpecificJobReady = hasJdInput && !jdTooShort && !jdTooLong;

  const canSubmitCv =
    inputMode === 'upload' ? Boolean(selectedFile) : trimmedLength >= 200;
  const canSubmit = canSubmitCv && isJdValid;

  // Initial page reveal (subtle, once on mount)
  useGSAP(
    () => {
      if (!pageRef.current) return;
      const mm = gsap.matchMedia();
      mm.add(
        MOTION_QUERIES,
        (context) => {
          if (!context.conditions?.canAnimate) return;
          const tl = gsap.timeline({ defaults: { ease: 'power3.out' } });
          tl.from('[data-analyze-head]', {
            y: 12,
            opacity: 0,
            duration: 0.42,
            clearProps: 'transform,opacity',
          })
            .from(
              '[data-analyze-panel]',
              {
                y: 14,
                opacity: 0.88,
                duration: 0.44,
                stagger: 0.07,
                clearProps: 'transform,opacity',
              },
              '-=0.26'
            )
            .from(
              '[data-idle-tile]',
              {
                y: 12,
                opacity: 0.88,
                duration: 0.38,
                stagger: 0.05,
                clearProps: 'transform,opacity',
              },
              '-=0.28'
            );
        },
        pageRef
      );
      return () => mm.revert();
    },
    { scope: pageRef }
  );

  // Subtle badge transition when toggling between corpus search and specific pasted JD
  useGSAP(
    () => {
      if (!jdCardRef.current || !jdModeBadgeRef.current) return;
      const mm = gsap.matchMedia();
      mm.add(
        MOTION_QUERIES,
        (context) => {
          if (!context.conditions?.canAnimate || !jdModeBadgeRef.current) return;
          gsap.fromTo(
            jdModeBadgeRef.current,
            { y: 4, opacity: 0.6 },
            {
              y: 0,
              opacity: 1,
              duration: 0.24,
              ease: 'power2.out',
              clearProps: 'transform,opacity',
            }
          );
        },
        jdCardRef
      );
      return () => mm.revert();
    },
    {
      scope: jdCardRef,
      dependencies: [isSpecificJobReady],
      revertOnUpdate: true,
    }
  );

  // Discrete screen-reader announcement only on stage changes or completion (excludes timer ticks & token tail)
  const statusAnnouncement = useMemo(() => {
    if (isLoading && activeStep) {
      if (isPastedMode) {
        const pastedOrder: PipelineStep[] = ['extract', 'score', 'rank'];
        const pIdx = pastedOrder.indexOf(activeStep);
        if (pIdx >= 0) {
          const pLabel =
            activeStep === 'extract'
              ? 'Reading the CV (using your job description)'
              : activeStep === 'score'
                ? 'Scoring your job'
                : 'Ranking candidates';
          return `Stage ${pIdx + 1} of ${pastedOrder.length}: ${pLabel}.`;
        }
      }
      const idx = PIPELINE_STEPS.findIndex((s) => s.key === activeStep);
      const step = PIPELINE_STEPS[idx];
      if (step) {
        return `Stage ${idx + 1} of ${PIPELINE_STEPS.length}: ${step.label}.`;
      }
    }
    if (!isLoading && results) {
      if (!results.retrieved && results.matches.some((m) => m.jd === 'pasted')) {
        return `Scored your pasted job description in ${results.seconds.toFixed(1)} seconds.`;
      }
      return `Ranked ${results.matches.length} of ${results.pool} candidate jobs in ${results.seconds.toFixed(1)} seconds.`;
    }
    return '';
  }, [isLoading, isPastedMode, activeStep, results]);

  const switchMode = (nextMode: InputMode) => {
    setInputMode(nextMode);
    if (nextMode === 'upload') {
      setPastedText('');
    } else {
      setSelectedFile(null);
    }
  };

  const handleFileSelect = (file: File | null) => {
    setSelectedFile(file);
    if (file) {
      setPastedText('');
    }
  };

  const scrollResultsOnMobile = () => {
    if (typeof window !== 'undefined' && window.innerWidth < 1024) {
      const reduce = window.matchMedia(
        '(prefers-reduced-motion: reduce)'
      ).matches;
      const panel = document.getElementById('results-panel');
      panel?.scrollIntoView({
        behavior: reduce ? 'auto' : 'smooth',
        block: 'start',
      });
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok = await runMatch({
      file: inputMode === 'upload' ? selectedFile : null,
      text: inputMode === 'paste' ? pastedText : undefined,
      top: hasJdInput ? 1 : topJobs,
      asOf: asOf || undefined,
      jdText: hasJdInput ? normalizedJd : undefined,
      includeClosed,
    });
    if (ok) {
      scrollResultsOnMobile();
    }
  };

  const handleSelectHistoryRun = async (runId: number) => {
    const ok = await loadRun(runId);
    if (ok) {
      scrollResultsOnMobile();
    }
  };

  const handleNewAnalysis = () => {
    reset();
    setSelectedFile(null);
    setPastedText('');
    setPastedJd('');
    setLinkResetKey((k) => k + 1);
  };

  return (
    <>
      <Head>
        <title>Upload your CV: Matchly</title>
        <meta
          name="description"
          content="Upload a PDF, DOCX, or TXT CV or paste resume text to rank the top job matches, or score it against a pasted job description, with 7-dimension rule scores and verbatim quotes."
        />
      </Head>

      <div className="min-h-screen flex flex-col bg-ground text-body">
        <Header />

        <main
          ref={pageRef}
          id="main-content"
          className="flex-1 pt-[80px] sm:pt-[100px] pb-16"
        >
          <div className="wrap space-y-8">
            {/* Workspace Header */}
            <header data-analyze-head className="space-y-2 max-w-3xl">
              <h1 className="text-[30px] sm:text-[38px] leading-[1.1] text-ink">
                Match a CV against{' '}
                our job postings
              </h1>
              <p className="text-[16px] text-body leading-relaxed">
                Upload your CV or paste its text. Reading a new CV takes 20 to 60
                seconds; a CV you have matched before takes about 17 seconds.
              </p>
            </header>

            {/* Discrete polite status region (stage transitions & completion only; no timer or JSON stream spam) */}
            <div
              role="status"
              aria-live="polite"
              aria-atomic="true"
              className="sr-only"
            >
              {statusAnnouncement}
            </div>

            {/* 12-Column Bento Workspace */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Input Form + Recent Runs */}
              <div className="lg:col-span-4 space-y-6 min-w-0">
                <form
                  onSubmit={handleSubmit}
                  className="space-y-6"
                  noValidate
                >
                  {/* Card 1: Resume Source */}
                  <div
                    data-analyze-panel
                    className="bento-card p-5 sm:p-6 space-y-5"
                  >
                    {/* Segmented Input Mode Switch */}
                    <div className="space-y-2">
                      <h2 className="text-[17px] font-semibold text-ink">
                        Your CV
                      </h2>
                      <div
                        role="group"
                        aria-label="Resume input method"
                        className="grid grid-cols-2 gap-1.5 p-1 rounded-ctrl bg-ground border border-hairline"
                      >
                        <button
                          type="button"
                          disabled={isLoading}
                          aria-pressed={inputMode === 'upload'}
                          onClick={() => switchMode('upload')}
                          className={`min-h-[44px] px-3 rounded-[6px] text-[14px] font-medium transition-colors ${
                            inputMode === 'upload'
                              ? 'bg-card text-ink border border-hairline-strong'
                              : 'text-muted hover:text-ink border border-transparent'
                          }`}
                        >
                          Upload file
                        </button>
                        <button
                          type="button"
                          disabled={isLoading}
                          aria-pressed={inputMode === 'paste'}
                          onClick={() => switchMode('paste')}
                          className={`min-h-[44px] px-3 rounded-[6px] text-[14px] font-medium transition-colors ${
                            inputMode === 'paste'
                              ? 'bg-card text-ink border border-hairline-strong'
                              : 'text-muted hover:text-ink border border-transparent'
                          }`}
                        >
                          Paste CV text
                        </button>
                      </div>
                    </div>

                    {/* Active Input Control */}
                    {inputMode === 'upload' ? (
                      <FileUpload
                        selectedFile={selectedFile}
                        onFileSelect={handleFileSelect}
                        disabled={isLoading}
                      />
                    ) : (
                      <div className="space-y-2">
                        <div className="flex items-baseline justify-between gap-2">
                          <label
                            htmlFor="cv-text-input"
                            className="text-[14px] font-medium text-ink"
                          >
                            CV text
                          </label>
                          <span
                            className={`font-mono text-[12px] tabular-nums ${
                              trimmedLength >= 200 ? 'text-good' : 'text-muted'
                            }`}
                          >
                            {trimmedLength} / 200 min chars
                          </span>
                        </div>
                        <textarea
                          id="cv-text-input"
                          rows={8}
                          value={pastedText}
                          disabled={isLoading}
                          onChange={(e) => setPastedText(e.target.value)}
                          placeholder="Paste work history, skills, projects, and education..."
                          className="field-input resize-y min-h-[190px]"
                        />
                      </div>
                    )}
                  </div>

                  {/* Card 2: Optional Specific Job Description + Run Controls */}
                  <section
                    ref={jdCardRef}
                    data-analyze-panel
                    aria-labelledby="specific-jd-heading"
                    className="bento-card p-5 sm:p-6 space-y-4"
                  >
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <h2
                          id="specific-jd-heading"
                          className="text-[17px] font-semibold text-ink"
                        >
                          Match against a specific job
                        </h2>
                        <span
                          ref={jdModeBadgeRef}
                          className={`text-[13px] ${
                            isSpecificJobReady ? 'text-accent-text font-semibold' : 'text-muted'
                          }`}
                        >
                          {isSpecificJobReady ? 'Added' : 'Optional'}
                        </span>
                      </div>
                      <p className="text-[13.5px] text-muted leading-relaxed">
                        Leave blank to search all job postings, or paste
                        one posting to score your CV against that role alone.
                      </p>
                    </div>

                    <JdLinkField
                      idPrefix="jd"
                      disabled={isLoading}
                      resetKey={linkResetKey}
                      clearStatusKey={linkStatusResetKey}
                      onFetched={(result) => setPastedJd(result.text)}
                      onLoadingChange={setIsFetchingJd}
                    />

                    <JdTextField
                      idPrefix="jd"
                      label="Paste a job description"
                      value={pastedJd}
                      disabled={isLoading || isFetchingJd}
                      optionalClearHint
                      onChange={(next) => {
                        setPastedJd(next);
                        if (!next.trim()) setLinkStatusResetKey((k) => k + 1);
                      }}
                      onClear={() => {
                        setPastedJd('');
                        setLinkStatusResetKey((k) => k + 1);
                      }}
                    />

                    {/* Options stacked inside narrow lg:col-span-4 sidebar so 1024px never clips dates or labels */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-3 pt-3 border-t border-hairline">
                      <div className="space-y-1.5">
                        <label
                          htmlFor="top-jobs-select"
                          className="block text-[14px] font-medium text-ink"
                        >
                          Jobs to return
                        </label>
                        <select
                          id="top-jobs-select"
                          value={hasJdInput ? 1 : topJobs}
                          disabled={isLoading || hasJdInput}
                          onChange={(e) => setTopJobs(Number(e.target.value))}
                          className="field-input disabled:opacity-75"
                        >
                          {hasJdInput ? (
                            <option value={1}>1 job (your pasted job)</option>
                          ) : (
                            <>
                              <option value={3}>Top 3 jobs</option>
                              <option value={5}>Top 5 jobs</option>
                              <option value={10}>Top 10 jobs</option>
                            </>
                          )}
                        </select>
                      </div>

                      <div className="space-y-1.5">
                        <label
                          htmlFor="as-of-input"
                          className="block text-[14px] font-medium text-ink"
                        >
                          Experience up to
                        </label>
                        <input
                          id="as-of-input"
                          type="date"
                          value={asOf}
                          disabled={isLoading}
                          onChange={(e) => setAsOf(e.target.value)}
                          className="field-input font-mono text-[15px]"
                        />
                      </div>
                    </div>

                    <label className="flex items-start gap-2.5 text-[14px] text-ink">
                      <input
                        type="checkbox"
                        checked={includeClosed}
                        disabled={isLoading || hasJdInput}
                        onChange={(e) => setIncludeClosed(e.target.checked)}
                        className="mt-1 h-4 w-4 shrink-0"
                      />
                      <span>
                        Include closed jobs
                        <span className="block text-[12.5px] text-muted leading-snug">
                          Untick to leave out jobs whose hiring closed before the Experience up to date.
                        </span>
                      </span>
                    </label>

                    {/* Primary Action */}
                    <button
                      type="submit"
                      disabled={
                        !canSubmit ||
                        isLoading ||
                        isLoadingHistoryRun ||
                        isFetchingJd
                      }
                      className="btn-primary w-full"
                    >
                      {isLoading ? (
                        <span className="font-mono tabular-nums">
                          Matching CV… ({elapsedSeconds}&nbsp;s)
                        </span>
                      ) : (
                        <>
                          <span>
                            {isSpecificJobReady
                              ? 'Match against this job'
                              : 'Run CV match'}
                          </span>
                          <ArrowRightIcon
                            className="w-4 h-4 m-arrow"
                            aria-hidden="true"
                          />
                        </>
                      )}
                    </button>
                  </section>
                </form>

                {/* Recent Runs Bento Card (/api/history) */}
                <section
                  data-analyze-panel
                  aria-labelledby="recent-runs-heading"
                  className="bento-card p-5 sm:p-6 space-y-4"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h2
                      id="recent-runs-heading"
                      className="text-[17px] font-semibold text-ink"
                    >
                      Recent runs
                    </h2>
                    <span className="font-mono text-[12px] text-muted">
                      {history.length} saved
                    </span>
                  </div>

                  {history.length === 0 ? (
                    <p className="text-[14px] text-muted leading-relaxed">
                      Your matches are saved here so you can reopen them.
                    </p>
                  ) : (
                    <ul className="divide-y divide-[var(--line)] -mx-2">
                      {history.map((run) => {
                        const lead = run.top?.[0];
                        const isPastedRun = lead?.jd === 'pasted';
                        const isSelected = results?.run_id === run.run_id;
                        return (
                          <li key={run.run_id}>
                            <button
                              type="button"
                              disabled={isLoading || isLoadingHistoryRun}
                              onClick={() => handleSelectHistoryRun(run.run_id)}
                              className={`w-full text-left rounded-[8px] px-2 py-3 min-h-[56px] transition-colors disabled:opacity-55 ${
                                isSelected ? 'bg-accent-soft' : 'hover:bg-surface'
                              }`}
                            >
                              <div className="flex items-baseline justify-between gap-3">
                                <span className="text-[15px] font-medium text-ink truncate">
                                  {lead?.title ||
                                    (isPastedRun ? 'Your pasted job' : lead?.jd) ||
                                    'Saved match run'}
                                </span>
                                {typeof lead?.fit === 'number' && (
                                  <span className="text-[15px] font-semibold text-ink shrink-0 tabular-nums">
                                    {Math.round(lead.fit)}
                                  </span>
                                )}
                              </div>
                              <div className="flex items-baseline justify-between gap-3 mt-0.5 text-[13px] text-muted tabular-nums">
                                <span className="truncate">
                                  {isPastedRun ? 'Pasted job, ' : ''}
                                  {lead?.grade ? lead.grade.replace(' Fit', ' fit') : 'Saved run'}
                                  {run.feedback > 0 ? `, ${run.feedback} feedback` : ''}
                                </span>
                                {run.created && <span className="shrink-0">{formatRunTimestamp(run.created)}</span>}
                              </div>
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </section>
              </div>

              {/* Right Column: Live Stream / Ranked Results / Idle Spec */}
              <div
                id="results-panel"
                className="lg:col-span-8 space-y-5 min-w-0"
              >
                {/* Error Alert */}
                {error && (
                  <div
                    role="alert"
                    className="bento-card border-bad-line bg-bad-bg p-4 sm:p-5 flex items-start gap-3"
                  >
                    <ExclamationCircleIcon
                      className="w-5 h-5 text-bad shrink-0 mt-0.5"
                      aria-hidden="true"
                    />
                    <div className="space-y-1 min-w-0">
                      <p className="text-[15px] font-medium text-bad">
                        Matching could not be completed
                      </p>
                      <p className="text-[14px] text-ink [overflow-wrap:anywhere] break-words">
                        {error}
                      </p>
                    </div>
                  </div>
                )}

                {/* Live SSE Streaming Card */}
                {isLoading && (
                  <MatchProgress
                    heading={
                      isPastedMode
                        ? 'Matching CV against your job description'
                        : 'Running the matching pipeline'
                    }
                    isPastedMode={isPastedMode}
                    elapsedSeconds={elapsedSeconds}
                    activeStep={activeStep}
                    completedSteps={completedSteps}
                    streamTokens={streamTokens}
                    streamTail={streamTail}
                  />
                )}

                {/* Ranked Results */}
                {!isLoading && results && (
                  <AnalysisResults
                    result={results}
                    onNewAnalysis={handleNewAnalysis}
                    onFeedbackSaved={refreshHistory}
                  />
                )}

                {/* Idle Bento Workspace State */}
                {!isLoading && !results && (
                  <div
                    data-analyze-panel
                    className="bento-card p-6 sm:p-8 space-y-6"
                  >
                    <div className="space-y-3 max-w-2xl">
                      <h2 className="text-[24px] sm:text-[28px] leading-[1.18] text-ink">
                        Your results will appear here
                      </h2>
                      <p className="text-[16px] text-body leading-relaxed">
                        Upload your CV or paste its text on the left. You can also
                        reopen an earlier match from Recent runs.
                      </p>
                    </div>

                    <ul className="border-t border-hairline divide-y divide-[var(--line)]">
                      {[
                        ['Fit and verdict', 'Each job gets a fit out of 100 and a verdict: good fit, potential fit or no fit.'],
                        ['Evidence from your CV', 'The lines of your CV each check is based on, quoted word for word.'],
                        ['What is missing', 'Skills the job asks for that your CV does not show, and checks the posting gives no information for.'],
                        ['Your verdict', 'Mark a result as useful or not, or give your own verdict; it is saved with the run.'],
                      ].map(([title, body]) => (
                        <li key={title} data-idle-tile className="py-4 grid grid-cols-1 sm:grid-cols-[200px_1fr] gap-1 sm:gap-6">
                          <h3 className="text-[16px] font-semibold text-ink">{title}</h3>
                          <p className="text-[15px] text-body leading-relaxed">{body}</p>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          </div>
        </main>

        <Footer hideClosingCta />
      </div>
    </>
  );
};

export default AnalyzePage;
