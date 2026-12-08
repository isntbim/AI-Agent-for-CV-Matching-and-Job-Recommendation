// Thumbs up/down and verdict override controls for saving feedback on one match.
import React, { useState, useEffect } from 'react';
import toast from 'react-hot-toast';
import {
  HandThumbUpIcon,
  HandThumbDownIcon,
} from '@heroicons/react/24/outline';
import {
  FitGrade,
  SavedFeedback,
  submitFeedback,
} from '../../services/api';

interface MatchFeedbackProps {
  runId: number;
  jd: string;
  matchGrade: FitGrade;
  rank: number;
  initialFeedback?: SavedFeedback;
  onFeedbackSaved?: () => void;
}

const voteBtn = (active: boolean, tone: 'good' | 'bad') =>
  `inline-flex items-center gap-1.5 min-h-[44px] px-3.5 rounded-[10px] border text-[14px] font-medium transition-colors disabled:opacity-50 ${
    active
      ? tone === 'good'
        ? 'bg-good-bg text-good border-good-line'
        : 'bg-bad-bg text-bad border-bad-line'
      : 'text-ink border-hairline-strong hover:border-ink'
  }`;

const MatchFeedback: React.FC<MatchFeedbackProps> = ({
  runId,
  jd,
  matchGrade,
  rank,
  initialFeedback,
  onFeedbackSaved,
}) => {
  const [vote, setVote] = useState<1 | -1 | null>(initialFeedback?.vote ?? null);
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
  }, [initialFeedback, runId, jd]);

  const persistFeedback = async (
    nextVote: 1 | -1,
    nextGrade: FitGrade | ''
  ) => {
    setIsSavingFeedback(true);
    try {
      await submitFeedback({
        run_id: runId,
        jd,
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
    if (clickedVote === 1 && nextGrade && nextGrade !== matchGrade) {
      nextGrade = '';
    }
    if (clickedVote === -1 && nextGrade && nextGrade === matchGrade) {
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
    const impliedVote: 1 | -1 = selected === matchGrade ? 1 : -1;
    void persistFeedback(impliedVote, selected);
  };

  const selectId = `verdict-${runId ?? 'live'}-${jd}-${rank}`;

  return (
    <div className="flex flex-wrap items-center gap-2">
      <button
        type="button"
        disabled={isSavingFeedback}
        onClick={() => handleVoteClick(1)}
        aria-pressed={vote === 1}
        className={voteBtn(vote === 1, 'good')}
      >
        <HandThumbUpIcon className="w-4 h-4 shrink-0" aria-hidden="true" />
        <span>Good match</span>
      </button>
      <button
        type="button"
        disabled={isSavingFeedback}
        onClick={() => handleVoteClick(-1)}
        aria-pressed={vote === -1}
        className={voteBtn(vote === -1, 'bad')}
      >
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
  );
};

export default MatchFeedback;
