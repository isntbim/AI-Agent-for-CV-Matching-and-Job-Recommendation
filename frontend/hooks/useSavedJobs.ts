// Saved recruiter jobs state and CRUD actions for the "My jobs" section.
import { useState, useMemo, useEffect, useCallback } from 'react';
import toast from 'react-hot-toast';
import { deleteJd, listJds, SavedJdSummary } from '../services/api';

export function useSavedJobs() {
  const [savedJds, setSavedJds] = useState<SavedJdSummary[]>([]);
  const [isLoadingJds, setIsLoadingJds] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [selectedJdId, setSelectedJdId] = useState<number | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);

  const refreshSavedJds = useCallback(async (selectId?: number | null) => {
    setListError(null);
    try {
      const rows = await listJds();
      setSavedJds(rows);
      setSelectedJdId((prev) => {
        if (typeof selectId === 'number') {
          return rows.some((r) => r.id === selectId)
            ? selectId
            : rows[0]?.id ?? null;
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

  const selectedJd = useMemo(
    () => savedJds.find((jd) => jd.id === selectedJdId) ?? null,
    [savedJds, selectedJdId]
  );

  const deleteJob = useCallback(
    async (jd: SavedJdSummary) => {
      if (deletingId !== null) return;
      if (
        typeof window !== 'undefined' &&
        !window.confirm(`Delete "${jd.title}"?`)
      ) {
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
    },
    [deletingId, refreshSavedJds]
  );

  return {
    savedJds,
    isLoadingJds,
    listError,
    selectedJdId,
    setSelectedJdId,
    selectedJd,
    deletingId,
    refreshSavedJds,
    deleteJob,
  };
}
