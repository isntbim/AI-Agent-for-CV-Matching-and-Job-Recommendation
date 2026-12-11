// Section C of the recruiter page: upload or paste a CV, run match against the selected job, and display results.
import React, { useState, useMemo, useEffect } from 'react';
import {
  ArrowRightIcon,
  ExclamationCircleIcon,
} from '@heroicons/react/24/outline';
import FileUpload from '../FileUpload';
import AnalysisResults from '../AnalysisResults';
import MatchProgress from '../MatchProgress';
import { formatTopWeights } from './SavedJobsList';
import { UseAnalysisReturn } from '../../hooks/useAnalysis';
import {
  PipelineStep,
  SavedJdSummary,
  todayIsoDate,
} from '../../services/api';

type InputMode = 'upload' | 'paste';

interface ScoreCvPanelProps {
  job: SavedJdSummary | null;
  analysis: UseAnalysisReturn;
}

const ScoreCvPanel: React.FC<ScoreCvPanelProps> = ({ job, analysis }) => {
  const [inputMode, setInputMode] = useState<InputMode>('upload');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedText, setPastedText] = useState('');
  const [asOf, setAsOf] = useState<string>(() => todayIsoDate());

  // every CV for a job is measured to the same day: the end of its hiring window when it has one
  const jobUntil = job?.hiring_until ?? null;
  useEffect(() => {
    setAsOf(jobUntil ?? todayIsoDate());
  }, [job?.id, jobUntil]);

  const {
    isLoading,
    elapsedSeconds,
    activeStep,
    completedSteps,
    streamTokens,
    streamTail,
    results,
    error,
    runMatch,
    refreshHistory,
    reset,
  } = analysis;

  const trimmedCvLength = pastedText.trim().length;
  const canSubmitCv =
    inputMode === 'upload' ? Boolean(selectedFile) : trimmedCvLength >= 200;
  const canRunMatch = job !== null && canSubmitCv && !isLoading;

  const statusAnnouncement = useMemo(() => {
    if (isLoading && activeStep) {
      const order: PipelineStep[] = ['extract', 'score', 'rank'];
      const idx = order.indexOf(activeStep);
      if (idx >= 0) {
        const label =
          activeStep === 'extract'
            ? 'Reading the CV'
            : activeStep === 'score'
              ? 'Scoring your job'
              : 'Ranking candidates';
        return `Stage ${idx + 1} of ${order.length}: ${label}.`;
      }
    }
    if (!isLoading && results) {
      return `Scored candidate CV in ${results.seconds.toFixed(1)} seconds.`;
    }
    return '';
  }, [isLoading, activeStep, results]);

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

  const handleRunMatch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!job) return;
    const ok = await runMatch({
      file: inputMode === 'upload' ? selectedFile : null,
      text: inputMode === 'paste' ? pastedText : undefined,
      asOf: asOf || undefined,
      jdId: job.id,
    });
    if (ok) {
      scrollResultsOnMobile();
    }
  };

  const handleNewAnalysis = () => {
    reset();
    setSelectedFile(null);
    setPastedText('');
  };

  return (
    <div id="results-panel" className="lg:col-span-7 space-y-5 min-w-0">
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="sr-only"
      >
        {statusAnnouncement}
      </div>

      <section
        aria-labelledby="score-cv-heading"
        className="bento-card p-5 sm:p-6 space-y-5"
      >
        <div className="space-y-1.5">
          <h2
            id="score-cv-heading"
            className="text-[17px] font-semibold text-ink"
          >
            Score a CV against the selected job
          </h2>
          {job ? (
            <div className="rounded-ctrl bg-ground border border-hairline px-3.5 py-2.5 space-y-0.5">
              <p className="text-[14px] font-medium text-ink truncate">
                Selected: {job.title}
              </p>
              <p className="text-[12.5px] text-muted">
                Top weights: {formatTopWeights(job.weights)}
              </p>
            </div>
          ) : (
            <p className="text-[13.5px] text-muted leading-relaxed">
              Save or select a job in &ldquo;My jobs&rdquo; to score a candidate
              CV against it.
            </p>
          )}
        </div>

        <form onSubmit={handleRunMatch} className="space-y-5" noValidate>
          <div className="space-y-2">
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
                  htmlFor="recruiter-cv-text"
                  className="text-[14px] font-medium text-ink"
                >
                  CV text
                </label>
                <span
                  className={`font-mono text-[12px] tabular-nums ${
                    trimmedCvLength >= 200 ? 'text-good' : 'text-muted'
                  }`}
                >
                  {trimmedCvLength} / 200 min chars
                </span>
              </div>
              <textarea
                id="recruiter-cv-text"
                rows={7}
                value={pastedText}
                disabled={isLoading}
                onChange={(e) => setPastedText(e.target.value)}
                placeholder="Paste candidate work history, skills, projects, and education..."
                className="field-input resize-y min-h-[170px]"
              />
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-[200px_1fr] gap-3 items-end pt-2 border-t border-hairline">
            <div className="space-y-1.5">
              <label
                htmlFor="recruiter-as-of"
                className="block text-[14px] font-medium text-ink"
              >
                Experience up to
              </label>
              <input
                id="recruiter-as-of"
                type="date"
                value={asOf}
                disabled={isLoading}
                onChange={(e) => setAsOf(e.target.value)}
                className="field-input font-mono text-[15px]"
              />
            </div>

            <button
              type="submit"
              disabled={!canRunMatch}
              className="btn-primary w-full"
            >
              {isLoading ? (
                <span className="font-mono tabular-nums">
                  Scoring CV… ({elapsedSeconds}&nbsp;s)
                </span>
              ) : (
                <>
                  <span>Score CV against selected job</span>
                  <ArrowRightIcon
                    className="w-4 h-4 m-arrow"
                    aria-hidden="true"
                  />
                </>
              )}
            </button>
          </div>
        </form>
      </section>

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
          heading={`Scoring CV against ${job?.title || 'selected job'}`}
          isPastedMode
          elapsedSeconds={elapsedSeconds}
          activeStep={activeStep}
          completedSteps={completedSteps}
          streamTokens={streamTokens}
          streamTail={streamTail}
          skippedLabel="Using the selected job"
          skippedDetail="Corpus search skipped — scoring your saved job directly"
        />
      )}

      {/* Results */}
      {!isLoading && results && (
        <AnalysisResults
          result={results}
          onNewAnalysis={handleNewAnalysis}
          onFeedbackSaved={refreshHistory}
        />
      )}
    </div>
  );
};

export default ScoreCvPanel;
