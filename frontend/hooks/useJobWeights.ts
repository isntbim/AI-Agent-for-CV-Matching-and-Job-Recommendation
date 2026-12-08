// Recruiter requirement-weight sliders state and browser persistence (matchly.weights).
import { useState, useMemo, useEffect } from 'react';
import toast from 'react-hot-toast';
import {
  DIMENSION_WEIGHTS,
  SCORE_DIMENSIONS,
  ScoreDimension,
} from '../services/api';

export type WeightMap = Record<ScoreDimension, number>;

export const DIMENSION_LABELS: Record<ScoreDimension, string> = {
  skills: 'Skills',
  title: 'Title',
  experience: 'Experience',
  education: 'Education',
  industry: 'Industry',
  location: 'Location',
  salary: 'Salary',
};

const WEIGHTS_STORAGE_KEY = 'matchly.weights';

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

export function useJobWeights() {
  const [weights, setWeights] = useState<WeightMap>(defaultWeights);
  const [rememberedNote, setRememberedNote] = useState(false);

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

  const weightTotal = useMemo(
    () => SCORE_DIMENSIONS.reduce((sum, dim) => sum + weights[dim], 0),
    [weights]
  );

  const changeWeight = (dim: ScoreDimension, value: number) => {
    setWeights((prev) => ({ ...prev, [dim]: value }));
    if (rememberedNote) setRememberedNote(false);
  };

  const rememberWeights = () => {
    if (weightTotal <= 0) return;
    try {
      window.localStorage.setItem(WEIGHTS_STORAGE_KEY, JSON.stringify(weights));
      setRememberedNote(true);
      toast.success('Weights remembered in this browser.');
    } catch {
      toast.error('Could not save weights to browser storage.');
    }
  };

  const resetWeights = () => {
    setWeights(defaultWeights());
    setRememberedNote(false);
  };

  return {
    weights,
    setWeights,
    weightTotal,
    rememberedNote,
    changeWeight,
    rememberWeights,
    resetWeights,
  };
}
