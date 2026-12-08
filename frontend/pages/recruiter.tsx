import React, { useState, useMemo, useEffect, useCallback } from 'react';
import Head from 'next/head';
import toast from 'react-hot-toast';
import {
  ArrowRightIcon,
  ExclamationCircleIcon,
  PencilSquareIcon,
  TrashIcon,
} from '@heroicons/react/24/outline';
import Header from '../components/Header';
import Footer from '../components/Footer';
import FileUpload from '../components/FileUpload';
import AnalysisResults from '../components/AnalysisResults';
import WeightShareBar from '../components/WeightShareBar';
import JdLinkField from '../components/JdLinkField';
import JdTextField, { measureJdText } from '../components/JdTextField';
import MatchProgress from '../components/MatchProgress';
import { useAnalysis } from '../hooks/useAnalysis';
import {
  deleteJd,
  updateJd,
  DIMENSION_WEIGHTS,
  DuplicateJdError,
  DuplicateJdMatch,
  listJds,
  PipelineStep,
  SavedJdSummary,
  saveJd,
  SCORE_DIMENSIONS,
  ScoreDimension,
  todayIsoDate,
} from '../services/api';

type InputMode = 'upload' | 'paste';
type WeightMap = Record<ScoreDimension, number>;

const WEIGHTS_STORAGE_KEY = 'matchly.weights';

const DIMENSION_LABELS: Record<ScoreDimension, string> = {
  skills: 'Skills',
  title: 'Title',
  experience: 'Experience',
  education: 'Education',
  industry: 'Industry',
  location: 'Location',
  salary: 'Salary',
};

function defaultWeights(): WeightMap {
  return { ...DIMENSION_WEIGHTS };
}

function parseStoredWeights(raw: string | null): WeightMap | null {
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null;
    }
    const keys = Object.keys(parsed);
    if (keys.length !== SCORE_DIMENSIONS.length) {
      return null;
    }
    const out = {} as WeightMap;
    let sum = 0;
    for (const dim of SCORE_DIMENSIONS) {
      const value = parsed[dim];
      if (
        typeof value !== 'number' ||
        !Number.isFinite(value) ||
        value < 0 ||
        value > 100
      ) {
        return null;
      }
      const rounded = Math.round(value);
      out[dim] = rounded;
      sum += rounded;
    }
    return sum > 0 ? out : null;
  } catch {
    return null;
  }
}

function formatTimestamp(iso: string): string {
  if (!iso) return '';
  return iso.replace('T', ' ').slice(0, 16);
}

function formatTopWeights(weights: Record<ScoreDimension, number>): string {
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

const RecruiterPage: React.FC = () => {
  // Section A: Post a job
  const [sourceUrl, setSourceUrl] = useState('');
  const [isFetchingLink, setIsFetchingLink] = useState(false);
  const [linkResetKey, setLinkResetKey] = useState(0);
  const [linkStatusResetKey, setLinkStatusResetKey] = useState(0);

  const [jobTitle, setJobTitle] = useState('');
  const [jobText, setJobText] = useState('');
  const [weights, setWeights] = useState<WeightMap>(defaultWeights);
  const [rememberedNote, setRememberedNote] = useState(false);
  const [isSavingJob, setIsSavingJob] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [duplicateMatches, setDuplicateMatches] = useState<
    DuplicateJdMatch[] | null
  >(null);

  // Section B: My jobs
  const [savedJds, setSavedJds] = useState<SavedJdSummary[]>([]);
  const [isLoadingJds, setIsLoadingJds] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [selectedJdId, setSelectedJdId] = useState<number | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  // editing a saved job: only its title and weights change; its text stays fixed
  const [editingId, setEditingId] = useState<number | null>(null);

  // Section C: Score a CV against the selected job
  const [inputMode, setInputMode] = useState<InputMode>('upload');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedText, setPastedText] = useState('');
  const [asOf, setAsOf] = useState<string>(() => todayIsoDate());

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
  } = useAnalysis();

  // Load saved recruiter weights from localStorage on client mount only
  useEffect(() => {
    try {
      const stored = parseStoredWeights(
        window.localStorage.getItem(WEIGHTS_STORAGE_KEY)
      );
      if (stored) {
        setWeights(stored);
      }
    } catch {
      // Ignore storage errors in restricted contexts
    }
  }, []);

  const refreshSavedJds = useCallback(async (selectId?: number | null) => {
    setListError(null);
    try {
      const rows = await listJds();
      setSavedJds(rows);
      setSelectedJdId((prev) => {
        if (typeof selectId === 'number') {
          return rows.some((r) => r.id === selectId) ? selectId : rows[0]?.id ?? null;
        }
        if (prev !== null && rows.some((r) => r.id === prev)) {
          return prev;
        }
        return rows[0]?.id ?? null;
      });
    } catch (err) {
      setListError(
        err instanceof Error ? err.message : 'Failed to load saved jobs.'
      );
    } finally {
      setIsLoadingJds(false);
    }
  }, []);

  useEffect(() => {
    void refreshSavedJds();
  }, [refreshSavedJds]);

  const { normalized: normalizedJd, length: jdLength } = useMemo(
    () => measureJdText(jobText),
    [jobText]
  );
  const isJdValid = jdLength >= 200 && jdLength <= 12000;

  const weightTotal = useMemo(
    () => SCORE_DIMENSIONS.reduce((sum, dim) => sum + weights[dim], 0),
    [weights]
  );

  const canSaveJob =
    jobTitle.trim().length > 0 &&
    jobTitle.trim().length <= 200 &&
    (editingId !== null || isJdValid) &&
    weightTotal > 0 &&
    !isSavingJob &&
    !isFetchingLink;

  const selectedJd = useMemo(
    () => savedJds.find((jd) => jd.id === selectedJdId) ?? null,
    [savedJds, selectedJdId]
  );

  const trimmedCvLength = pastedText.trim().length;
  const canSubmitCv =
    inputMode === 'upload' ? Boolean(selectedFile) : trimmedCvLength >= 200;
  const canRunMatch = selectedJd !== null && canSubmitCv && !isLoading;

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

  const handleWeightChange = (dim: ScoreDimension, value: number) => {
    setWeights((prev) => ({ ...prev, [dim]: value }));
    if (rememberedNote) setRememberedNote(false);
    if (saveError) setSaveError(null);
  };

  const handleRememberWeights = () => {
    if (weightTotal <= 0) return;
    try {
      window.localStorage.setItem(WEIGHTS_STORAGE_KEY, JSON.stringify(weights));
      setRememberedNote(true);
      toast.success('Weights remembered in this browser.');
    } catch {
      toast.error('Could not save weights to browser storage.');
    }
  };

  const handleResetWeights = () => {
    setWeights(defaultWeights());
    setRememberedNote(false);
    if (saveError) setSaveError(null);
  };

  const clearJobForm = () => {
    setJobTitle('');
    setJobText('');
    setSourceUrl('');
    setLinkResetKey((k) => k + 1);
    setSaveError(null);
    setDuplicateMatches(null);
    setEditingId(null);
  };

  const submitSaveJob = async (force: boolean) => {
    if (isSavingJob || isFetchingLink) return;

    const trimmedTitle = jobTitle.trim();
    if (!trimmedTitle) {
      setSaveError('Enter a job title before saving.');
      return;
    }
    if (editingId !== null) {
      setIsSavingJob(true);
      try {
        await updateJd(editingId, { title: trimmedTitle, weights });
        await refreshSavedJds(editingId);
        clearJobForm();
        toast.success('Job updated.');
      } catch (err) {
        setSaveError(err instanceof Error ? err.message : 'Failed to update job.');
      } finally {
        setIsSavingJob(false);
      }
      return;
    }
    if (!isJdValid) {
      setSaveError(
        'Job description must be between 200 and 12,000 characters.'
      );
      return;
    }
    if (weightTotal <= 0) {
      setSaveError('Set at least one dimension weight above 0.');
      return;
    }

    setIsSavingJob(true);
    setSaveError(null);
    if (force) {
      setDuplicateMatches(null);
    }
    try {
      const created = await saveJd(
        {
          title: trimmedTitle,
          text: normalizedJd.trim(),
          weights,
          source_url: sourceUrl.trim() || null,
        },
        force
      );
      await refreshSavedJds(created.id);
      clearJobForm();
      toast.success('Job saved.');
    } catch (err) {
      if (err instanceof DuplicateJdError) {
        setDuplicateMatches(err.matches);
        setSaveError(null);
      } else {
        setDuplicateMatches(null);
        setSaveError(
          err instanceof Error ? err.message : 'Failed to save job posting.'
        );
      }
    } finally {
      setIsSavingJob(false);
    }
  };

  const handleSaveJob = (e: React.FormEvent) => {
    e.preventDefault();
    void submitSaveJob(false);
  };

  const handleSaveAnyway = () => {
    void submitSaveJob(true);
  };

  const handleUseExisting = async (jdId: number) => {
    await refreshSavedJds(jdId);
    clearJobForm();
  };

  const handleEditJob = (jd: SavedJdSummary) => {
    clearJobForm();
    setEditingId(jd.id);
    setJobTitle(jd.title);
    setWeights(
      Object.fromEntries(
        SCORE_DIMENSIONS.map((dim) => [dim, Math.round(jd.weights[dim] * 100)])
      ) as WeightMap
    );
  };

  const handleDeleteJob = async (jd: SavedJdSummary) => {
    if (deletingId !== null) return;
    if (typeof window !== 'undefined' && !window.confirm(`Delete "${jd.title}"?`)) {
      return;
    }
    setDeletingId(jd.id);
    setListError(null);
    try {
      await deleteJd(jd.id);
      await refreshSavedJds();
      toast.success('Job deleted.');
    } catch (err) {
      setListError(
        err instanceof Error ? err.message : 'Failed to delete job.'
      );
    } finally {
      setDeletingId(null);
    }
  };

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
    if (!selectedJd) return;
    const ok = await runMatch({
      file: inputMode === 'upload' ? selectedFile : null,
      text: inputMode === 'paste' ? pastedText : undefined,
      asOf: asOf || undefined,
      jdId: selectedJd.id,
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
    <>
      <Head>
        <title>For recruiters: Matchly</title>
        <meta
          name="description"
          content="Save job descriptions with custom seven-dimension requirement weights and score candidate CVs against them."
        />
      </Head>

      <div className="min-h-screen flex flex-col bg-ground text-body">
        <Header />

        <main
          id="main-content"
          className="flex-1 pt-[80px] sm:pt-[100px] pb-16"
        >
          <div className="wrap space-y-8">
            <header className="space-y-2 max-w-3xl">
              <h1 className="text-[30px] sm:text-[38px] leading-[1.1] text-ink">
                Score CVs against your own job postings
              </h1>
              <p className="text-[16px] text-body leading-relaxed">
                Save a job with your own weights for the seven requirement
                checks, then score candidate CVs against it.
              </p>
            </header>

            <div
              role="status"
              aria-live="polite"
              aria-atomic="true"
              className="sr-only"
            >
              {statusAnnouncement}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Section A (Post a job) + Section B (My jobs) */}
              <div className="lg:col-span-5 space-y-6 min-w-0">
                {/* Section A: Post a job */}
                <section
                  aria-labelledby="post-job-heading"
                  className="bento-card p-5 sm:p-6 space-y-5"
                >
                  <div className="space-y-1">
                    <h2
                      id="post-job-heading"
                      className="text-[17px] font-semibold text-ink"
                    >
                      Post a job
                    </h2>
                    <p className="text-[13.5px] text-muted leading-relaxed">
                      Fetch from a CareerViet link or paste a job description,
                      set how much each check counts, and save.
                    </p>
                  </div>

                  <form
                    onSubmit={handleSaveJob}
                    className="space-y-4"
                    noValidate
                  >
                    {editingId !== null && (
                      <p role="status" className="text-[13.5px] text-ink rounded-ctrl bg-accent-soft px-3 py-2">
                        Editing a saved job: you can change its title and weights. To change its text, delete it and save it again.
                      </p>
                    )}

                    {/* CareerViet Link Fetch */}
                    {editingId === null && <JdLinkField
                      idPrefix="recruiter-jd"
                      disabled={isSavingJob}
                      resetKey={linkResetKey}
                      clearStatusKey={linkStatusResetKey}
                      onUrlChange={setSourceUrl}
                      onLoadingChange={setIsFetchingLink}
                      onFetched={(fetched, fetchedUrl) => {
                        setSourceUrl(fetchedUrl);
                        setJobText(fetched.text);
                        if (fetched.title) {
                          setJobTitle(fetched.title.slice(0, 200));
                        }
                        setDuplicateMatches(null);
                      }}
                    />}

                    {/* Job Title */}
                    <div className="space-y-1.5">
                      <label
                        htmlFor="recruiter-jd-title"
                        className="block text-[14px] font-medium text-ink"
                      >
                        Job title
                      </label>
                      <input
                        id="recruiter-jd-title"
                        type="text"
                        maxLength={200}
                        value={jobTitle}
                        disabled={isFetchingLink || isSavingJob}
                        onChange={(e) => {
                          setJobTitle(e.target.value);
                          if (saveError) setSaveError(null);
                          if (duplicateMatches) setDuplicateMatches(null);
                        }}
                        placeholder="e.g. Senior Backend Engineer"
                        className="field-input"
                      />
                    </div>

                    {/* JD Textarea */}
                    {editingId === null && <JdTextField
                      idPrefix="recruiter-jd"
                      label="Job description"
                      value={jobText}
                      disabled={isFetchingLink || isSavingJob}
                      onChange={(next) => {
                        setJobText(next);
                        if (!next.trim()) setLinkStatusResetKey((k) => k + 1);
                        if (saveError) setSaveError(null);
                        if (duplicateMatches) setDuplicateMatches(null);
                      }}
                    />}

                    {/* 7 Dimension Weight Sliders */}
                    <div className="space-y-3 pt-3 border-t border-hairline">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <span className="text-[14px] font-medium text-ink">
                          Requirement weights
                        </span>
                        {weightTotal <= 0 && (
                          <span className="text-[12px] text-bad font-medium">
                            Set at least one weight above 0
                          </span>
                        )}
                      </div>
                      <WeightShareBar
                        items={SCORE_DIMENSIONS.map((dim) => ({
                          key: dim,
                          label: DIMENSION_LABELS[dim],
                          value: weights[dim],
                        }))}
                      />
                      <p className="text-[12.5px] text-muted leading-snug">
                        Drag to set how much each check counts. Shares always add up to 100%.
                      </p>

                      <div className="grid grid-cols-[minmax(0,7.5rem)_1fr_2.75rem] items-center gap-x-3 gap-y-1.5">
                        {SCORE_DIMENSIONS.map((dim) => {
                          const value = weights[dim];
                          const pct =
                            weightTotal > 0
                              ? Math.round((value / weightTotal) * 100)
                              : 0;
                          const sliderId = `weight-slider-${dim}`;
                          const color = `var(--w-${SCORE_DIMENSIONS.indexOf(dim) + 1})`;
                          return (
                            <React.Fragment key={dim}>
                              <label
                                htmlFor={sliderId}
                                className="flex items-center gap-2 text-[13.5px] font-medium text-ink truncate"
                              >
                                <span
                                  aria-hidden="true"
                                  className="w-2.5 h-2.5 rounded-[3px] shrink-0"
                                  style={{ background: color }}
                                />
                                {DIMENSION_LABELS[dim]}
                              </label>
                              <input
                                id={sliderId}
                                type="range"
                                min={0}
                                max={100}
                                step={1}
                                value={value}
                                disabled={isSavingJob}
                                onChange={(e) =>
                                  handleWeightChange(
                                    dim,
                                    Number(e.target.value)
                                  )
                                }
                                aria-valuetext={`${pct}% of the score`}
                                style={{ '--c': color, '--p': `${value}%` } as React.CSSProperties}
                                className="weight-range w-full disabled:opacity-50"
                              />
                              <span className="font-mono text-[13px] text-ink tabular-nums text-right">
                                {pct}%
                              </span>
                            </React.Fragment>
                          );
                        })}
                      </div>

                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        <button
                          type="button"
                          disabled={isSavingJob || weightTotal <= 0}
                          onClick={handleRememberWeights}
                          className="btn-secondary text-[13.5px] min-h-[40px] px-3 py-1.5"
                        >
                          Remember these weights
                        </button>
                        <button
                          type="button"
                          disabled={isSavingJob}
                          onClick={handleResetWeights}
                          className="btn-secondary text-[13.5px] min-h-[40px] px-3 py-1.5"
                        >
                          Reset to defaults
                        </button>
                      </div>
                      {rememberedNote && (
                        <p className="text-[12.5px] text-good">
                          Saved as your default weights in this browser.
                        </p>
                      )}
                    </div>

                    {duplicateMatches && duplicateMatches.length > 0 && (
                      <div
                        role="alert"
                        className="rounded-panel border border-pot-line bg-pot-bg p-4 space-y-3"
                      >
                        <p className="text-[14px] font-medium text-ink">
                          This looks like a job you already saved:
                        </p>
                        <ul className="space-y-2">
                          {duplicateMatches.map((match) => (
                            <li
                              key={match.id}
                              className="flex flex-wrap items-center justify-between gap-2 rounded-ctrl bg-card border border-hairline px-3 py-2"
                            >
                              <div className="min-w-0">
                                <p className="text-[14px] font-medium text-ink truncate">
                                  {match.title}
                                </p>
                                <p className="font-mono text-[12px] text-muted tabular-nums">
                                  {Math.round(match.similarity * 100)}% similar
                                </p>
                              </div>
                              <button
                                type="button"
                                disabled={isSavingJob}
                                onClick={() => void handleUseExisting(match.id)}
                                className="btn-secondary text-[13px] min-h-[38px] px-3 py-1 shrink-0"
                              >
                                Use existing
                              </button>
                            </li>
                          ))}
                        </ul>
                        <div className="flex justify-end">
                          <button
                            type="button"
                            disabled={isSavingJob}
                            onClick={handleSaveAnyway}
                            className="btn-secondary text-[13.5px] min-h-[40px] px-3.5 py-1.5"
                          >
                            {isSavingJob ? 'Saving…' : 'Save anyway'}
                          </button>
                        </div>
                      </div>
                    )}

                    {saveError && (
                      <p
                        role="alert"
                        className="text-[13px] text-bad leading-snug"
                      >
                        {saveError}
                      </p>
                    )}

                    <button
                      type="submit"
                      disabled={!canSaveJob}
                      className="btn-primary w-full"
                    >
                      {isSavingJob ? 'Saving…' : editingId !== null ? 'Update title and weights' : 'Save job'}
                    </button>
                    {editingId !== null && (
                      <button type="button" onClick={clearJobForm} className="btn-secondary w-full">
                        Cancel editing
                      </button>
                    )}
                  </form>
                </section>

                {/* Section B: My jobs */}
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
                        {savedJds.length} saved
                      </span>
                    </div>
                    <p className="text-[13px] text-muted leading-relaxed">
                      Saved in this demo&apos;s database; no accounts, so
                      everyone sees the same list.
                    </p>
                  </div>

                  {listError && (
                    <p
                      role="alert"
                      className="text-[13px] text-bad leading-snug"
                    >
                      {listError}
                    </p>
                  )}

                  {isLoadingJds ? (
                    <p className="text-[14px] text-muted">Loading saved jobs…</p>
                  ) : savedJds.length === 0 ? (
                    <p className="text-[14px] text-muted leading-relaxed">
                      No saved jobs yet. Post a job above to start scoring CVs.
                    </p>
                  ) : (
                    <ul className="divide-y divide-[var(--line)] -mx-2">
                      {savedJds.map((jd) => {
                        const isSelected = jd.id === selectedJdId;
                        const topWeights = formatTopWeights(jd.weights);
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
                              disabled={isLoading}
                              onClick={() => setSelectedJdId(jd.id)}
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
                            </button>
                            <button
                              type="button"
                              disabled={isLoading}
                              aria-label={`Edit ${jd.title}`}
                              title={`Edit title and weights of ${jd.title}`}
                              onClick={() => handleEditJob(jd)}
                              className="inline-flex items-center justify-center w-[40px] h-[40px] rounded-ctrl border border-transparent text-muted hover:text-ink hover:border-hairline hover:bg-surface transition-colors shrink-0 disabled:opacity-50"
                            >
                              <PencilSquareIcon className="w-4 h-4" aria-hidden="true" />
                            </button>
                            <button
                              type="button"
                              disabled={isLoading || deletingId === jd.id}
                              aria-label={`Delete ${jd.title}`}
                              title={`Delete ${jd.title}`}
                              onClick={() => void handleDeleteJob(jd)}
                              className="inline-flex items-center justify-center w-[40px] h-[40px] rounded-ctrl border border-transparent text-muted hover:text-bad hover:border-bad-line hover:bg-bad-bg transition-colors shrink-0 disabled:opacity-50"
                            >
                              <TrashIcon
                                className="w-4 h-4"
                                aria-hidden="true"
                              />
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </section>
              </div>

              {/* Right Column: Section C (Score a CV against the selected job) + Results */}
              <div
                id="results-panel"
                className="lg:col-span-7 space-y-5 min-w-0"
              >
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
                    {selectedJd ? (
                      <div className="rounded-ctrl bg-ground border border-hairline px-3.5 py-2.5 space-y-0.5">
                        <p className="text-[14px] font-medium text-ink truncate">
                          Selected: {selectedJd.title}
                        </p>
                        <p className="text-[12.5px] text-muted">
                          Top weights: {formatTopWeights(selectedJd.weights)}
                        </p>
                      </div>
                    ) : (
                      <p className="text-[13.5px] text-muted leading-relaxed">
                        Save or select a job in &ldquo;My jobs&rdquo; to score a
                        candidate CV against it.
                      </p>
                    )}
                  </div>

                  <form
                    onSubmit={handleRunMatch}
                    className="space-y-5"
                    noValidate
                  >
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
                              trimmedCvLength >= 200
                                ? 'text-good'
                                : 'text-muted'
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
                    heading={`Scoring CV against ${selectedJd?.title || 'selected job'}`}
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
            </div>
          </div>
        </main>

        <Footer hideClosingCta />
      </div>
    </>
  );
};

export default RecruiterPage;
