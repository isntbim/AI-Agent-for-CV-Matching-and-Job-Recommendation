import React, { useEffect, useState } from 'react';
import { fetchJdFromLink, FetchJdResponse } from '../services/api';

export interface JdLinkFieldProps {
  idPrefix?: string;
  disabled?: boolean;
  resetKey?: number;
  clearStatusKey?: number;
  onFetched: (result: FetchJdResponse, url: string) => void;
  onUrlChange?: (url: string) => void;
  onLoadingChange?: (loading: boolean) => void;
}

const JdLinkField: React.FC<JdLinkFieldProps> = ({
  idPrefix = 'jd',
  disabled = false,
  resetKey = 0,
  clearStatusKey = 0,
  onFetched,
  onUrlChange,
  onLoadingChange,
}) => {
  const [url, setUrl] = useState('');
  const [isFetching, setIsFetching] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expired, setExpired] = useState(false);

  useEffect(() => {
    if (resetKey > 0) {
      setUrl('');
      setError(null);
      setExpired(false);
    }
  }, [resetKey]);

  useEffect(() => {
    if (clearStatusKey > 0) {
      setError(null);
      setExpired(false);
    }
  }, [clearStatusKey]);

  const inputId = `${idPrefix}-url-input`;
  const errorId = `${idPrefix}-fetch-error`;
  const expiredId = `${idPrefix}-expired-note`;
  const isDisabled = disabled || isFetching;

  const handleFetch = async () => {
    const trimmed = url.trim();
    if (!trimmed || isDisabled) return;
    setIsFetching(true);
    onLoadingChange?.(true);
    setError(null);
    setExpired(false);
    try {
      const result = await fetchJdFromLink(trimmed);
      setExpired(Boolean(result.expired));
      onFetched(result, trimmed);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Could not fetch the job description from this link.'
      );
    } finally {
      setIsFetching(false);
      onLoadingChange?.(false);
    }
  };

  return (
    <div className="space-y-1.5">
      <label htmlFor={inputId} className="block text-[14px] font-medium text-ink">
        Fetch from CareerViet link
      </label>
      <div className="flex items-stretch gap-2">
        <input
          id={inputId}
          type="url"
          value={url}
          disabled={isDisabled}
          aria-invalid={Boolean(error)}
          aria-describedby={
            error ? errorId : expired ? expiredId : undefined
          }
          onChange={(e) => {
            const next = e.target.value;
            setUrl(next);
            onUrlChange?.(next);
            if (error) setError(null);
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              void handleFetch();
            }
          }}
          placeholder="https://careerviet.vn/..."
          className="field-input flex-1 min-w-0"
        />
        <button
          type="button"
          disabled={isDisabled || !url.trim()}
          onClick={handleFetch}
          className="btn-secondary shrink-0 px-4"
        >
          {isFetching ? 'Fetching…' : 'Fetch'}
        </button>
      </div>
      {error && (
        <p id={errorId} role="alert" className="text-[13px] text-bad leading-snug">
          {error}
        </p>
      )}
      {expired && (
        <p id={expiredId} className="text-[13px] text-pot leading-snug">
          This posting has expired.
        </p>
      )}
    </div>
  );
};

export default JdLinkField;
