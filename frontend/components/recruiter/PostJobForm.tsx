// Section A of the recruiter page: create or edit a job posting and its 7 dimension weights.
import React, { useState, useMemo, useEffect } from 'react';
import toast from 'react-hot-toast';
import WeightShareBar from '../WeightShareBar';
import JdLinkField from '../JdLinkField';
import JdTextField, { measureJdText } from '../JdTextField';
import { DIMENSION_LABELS, useJobWeights, WeightMap } from '../../hooks/useJobWeights';
import { DuplicateJdError, DuplicateJdMatch, SavedJdSummary, saveJd, SCORE_DIMENSIONS, ScoreDimension, updateJd } from '../../services/api';

interface PostJobFormProps {
  editRequest: { job: SavedJdSummary } | null;
  onEditDone: () => void;
  onSaved: (jdId: number) => Promise<void>;
}

const PostJobForm: React.FC<PostJobFormProps> = ({ editRequest, onEditDone, onSaved }) => {
  const [sourceUrl, setSourceUrl] = useState('');
  const [isFetchingLink, setIsFetchingLink] = useState(false);
  const [linkResetKey, setLinkResetKey] = useState(0);
  const [linkStatusResetKey, setLinkStatusResetKey] = useState(0);
  const [jobTitle, setJobTitle] = useState('');
  const [jobText, setJobText] = useState('');
  const [isSavingJob, setIsSavingJob] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [duplicateMatches, setDuplicateMatches] = useState<DuplicateJdMatch[] | null>(null);

  const { weights, setWeights, weightTotal, rememberedNote, changeWeight, rememberWeights, resetWeights } = useJobWeights();

  // editing a saved job: only its title and weights change; its text stays fixed
  const editingId = editRequest?.job.id ?? null;

  useEffect(() => {
    if (!editRequest) return;
    const { job } = editRequest;
    setJobText('');
    setSourceUrl('');
    setLinkResetKey((k) => k + 1);
    setSaveError(null);
    setDuplicateMatches(null);
    setJobTitle(job.title);
    setWeights(
      Object.fromEntries(SCORE_DIMENSIONS.map((dim) => [dim, Math.round(job.weights[dim] * 100)])) as WeightMap
    );
  }, [editRequest, setWeights]);

  const { normalized: normalizedJd, length: jdLength } = useMemo(() => measureJdText(jobText), [jobText]);
  const isJdValid = jdLength >= 200 && jdLength <= 12000;

  const canSaveJob =
    jobTitle.trim().length > 0 && jobTitle.trim().length <= 200 &&
    (editingId !== null || isJdValid) && weightTotal > 0 && !isSavingJob && !isFetchingLink;

  const handleWeightChange = (dim: ScoreDimension, value: number) => {
    changeWeight(dim, value);
    if (saveError) setSaveError(null);
  };

  const handleResetWeights = () => {
    resetWeights();
    if (saveError) setSaveError(null);
  };

  const clearJobForm = () => {
    setJobTitle('');
    setJobText('');
    setSourceUrl('');
    setLinkResetKey((k) => k + 1);
    setSaveError(null);
    setDuplicateMatches(null);
    onEditDone();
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
        await onSaved(editingId);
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
      setSaveError('Job description must be between 200 and 12,000 characters.');
      return;
    }
    if (weightTotal <= 0) {
      setSaveError('Set at least one dimension weight above 0.');
      return;
    }

    setIsSavingJob(true);
    setSaveError(null);
    if (force) setDuplicateMatches(null);
    try {
      const created = await saveJd(
        { title: trimmedTitle, text: normalizedJd.trim(), weights, source_url: sourceUrl.trim() || null },
        force
      );
      await onSaved(created.id);
      clearJobForm();
      toast.success('Job saved.');
    } catch (err) {
      if (err instanceof DuplicateJdError) {
        setDuplicateMatches(err.matches);
        setSaveError(null);
      } else {
        setDuplicateMatches(null);
        setSaveError(err instanceof Error ? err.message : 'Failed to save job posting.');
      }
    } finally {
      setIsSavingJob(false);
    }
  };

  const handleSaveJob = (e: React.FormEvent) => {
    e.preventDefault();
    void submitSaveJob(false);
  };
  const handleSaveAnyway = () => { void submitSaveJob(true); };
  const handleUseExisting = async (jdId: number) => {
    await onSaved(jdId);
    clearJobForm();
  };

  return (
    <section aria-labelledby="post-job-heading" className="bento-card p-5 sm:p-6 space-y-5">
      <div className="space-y-1">
        <h2 id="post-job-heading" className="text-[17px] font-semibold text-ink">
          Post a job
        </h2>
        <p className="text-[13.5px] text-muted leading-relaxed">
          Fetch from a CareerViet link or paste a job description,
          set how much each check counts, and save.
        </p>
      </div>

      <form onSubmit={handleSaveJob} className="space-y-4" noValidate>
        {editingId !== null && (
          <p role="status" className="text-[13.5px] text-ink rounded-ctrl bg-accent-soft px-3 py-2">
            Editing a saved job: you can change its title and weights. To change its text, delete it and save it again.
          </p>
        )}

        {/* CareerViet Link Fetch */}
        {editingId === null && (
          <JdLinkField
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
          />
        )}

        {/* Job Title */}
        <div className="space-y-1.5">
          <label htmlFor="recruiter-jd-title" className="block text-[14px] font-medium text-ink">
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
        {editingId === null && (
          <JdTextField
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
          />
        )}

        {/* 7 Dimension Weight Sliders */}
        <div className="space-y-3 pt-3 border-t border-hairline">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <span className="text-[14px] font-medium text-ink">Requirement weights</span>
            {weightTotal <= 0 && (
              <span className="text-[12px] text-bad font-medium">
                Set at least one weight above 0
              </span>
            )}
          </div>
          <WeightShareBar
            items={SCORE_DIMENSIONS.map((dim) => ({ key: dim, label: DIMENSION_LABELS[dim], value: weights[dim] }))}
          />
          <p className="text-[12.5px] text-muted leading-snug">
            Drag to set how much each check counts. Shares always add up to 100%.
          </p>

          <div className="grid grid-cols-[minmax(0,7.5rem)_1fr_2.75rem] items-center gap-x-3 gap-y-1.5">
            {SCORE_DIMENSIONS.map((dim) => {
              const value = weights[dim];
              const pct = weightTotal > 0 ? Math.round((value / weightTotal) * 100) : 0;
              const sliderId = `weight-slider-${dim}`;
              const color = `var(--w-${SCORE_DIMENSIONS.indexOf(dim) + 1})`;
              return (
                <React.Fragment key={dim}>
                  <label htmlFor={sliderId} className="flex items-center gap-2 text-[13.5px] font-medium text-ink truncate">
                    <span aria-hidden="true" className="w-2.5 h-2.5 rounded-[3px] shrink-0" style={{ background: color }} />
                    {DIMENSION_LABELS[dim]}
                  </label>
                  <input
                    id={sliderId} type="range" min={0} max={100} step={1} value={value}
                    disabled={isSavingJob}
                    onChange={(e) => handleWeightChange(dim, Number(e.target.value))}
                    aria-valuetext={`${pct}% of the score`}
                    style={{ '--c': color, '--p': `${value}%` } as React.CSSProperties}
                    className="weight-range w-full disabled:opacity-50"
                  />
                  <span className="font-mono text-[13px] text-ink tabular-nums text-right">{pct}%</span>
                </React.Fragment>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <button type="button" disabled={isSavingJob || weightTotal <= 0} onClick={rememberWeights} className="btn-secondary text-[13.5px] min-h-[40px] px-3 py-1.5">
              Remember these weights
            </button>
            <button type="button" disabled={isSavingJob} onClick={handleResetWeights} className="btn-secondary text-[13.5px] min-h-[40px] px-3 py-1.5">
              Reset to defaults
            </button>
          </div>
          {rememberedNote && <p className="text-[12.5px] text-good">Saved as your default weights in this browser.</p>}
        </div>

        {duplicateMatches && duplicateMatches.length > 0 && (
          <div role="alert" className="rounded-panel border border-pot-line bg-pot-bg p-4 space-y-3">
            <p className="text-[14px] font-medium text-ink">This looks like a job you already saved:</p>
            <ul className="space-y-2">
              {duplicateMatches.map((match) => (
                <li key={match.id} className="flex flex-wrap items-center justify-between gap-2 rounded-ctrl bg-card border border-hairline px-3 py-2">
                  <div className="min-w-0">
                    <p className="text-[14px] font-medium text-ink truncate">{match.title}</p>
                    <p className="font-mono text-[12px] text-muted tabular-nums">{Math.round(match.similarity * 100)}% similar</p>
                  </div>
                  <button type="button" disabled={isSavingJob} onClick={() => void handleUseExisting(match.id)} className="btn-secondary text-[13px] min-h-[38px] px-3 py-1 shrink-0">
                    Use existing
                  </button>
                </li>
              ))}
            </ul>
            <div className="flex justify-end">
              <button type="button" disabled={isSavingJob} onClick={handleSaveAnyway} className="btn-secondary text-[13.5px] min-h-[40px] px-3.5 py-1.5">
                {isSavingJob ? 'Saving…' : 'Save anyway'}
              </button>
            </div>
          </div>
        )}

        {saveError && (
          <p role="alert" className="text-[13px] text-bad leading-snug">
            {saveError}
          </p>
        )}

        <button type="submit" disabled={!canSaveJob} className="btn-primary w-full">
          {isSavingJob ? 'Saving…' : editingId !== null ? 'Update title and weights' : 'Save job'}
        </button>
        {editingId !== null && (
          <button type="button" onClick={clearJobForm} className="btn-secondary w-full">
            Cancel editing
          </button>
        )}
      </form>
    </section>
  );
};

export default PostJobForm;
