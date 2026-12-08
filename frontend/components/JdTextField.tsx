import React from 'react';

export interface JdTextStats {
  normalized: string;
  length: number;
  hasInput: boolean;
  tooShort: boolean;
  tooLong: boolean;
}

export function measureJdText(raw: string): JdTextStats {
  const normalized = raw.replace(/\r\n/g, '\n').replace(/\r/g, '\n');
  const length = Array.from(normalized.trim()).length;
  const hasInput = length > 0;
  return {
    normalized,
    length,
    hasInput,
    tooShort: hasInput && length < 200,
    tooLong: length > 12000,
  };
}

export interface JdTextFieldProps {
  idPrefix?: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
  disabled?: boolean;
  optionalClearHint?: boolean;
  onClear?: () => void;
}

const JdTextField: React.FC<JdTextFieldProps> = ({
  idPrefix = 'jd',
  label,
  value,
  onChange,
  disabled = false,
  optionalClearHint = false,
  onClear,
}) => {
  const { length, hasInput, tooShort, tooLong } = measureJdText(value);
  const textareaId = `${idPrefix}-text-input`;
  const counterId = `${idPrefix}-char-counter`;
  const validationId = `${idPrefix}-validation-msg`;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <label htmlFor={textareaId} className="text-[14px] font-medium text-ink">
          {label}
        </label>
        <span
          id={counterId}
          className={`font-mono text-[12px] tabular-nums ${
            !hasInput
              ? 'text-muted'
              : tooLong
                ? 'text-bad'
                : tooShort
                  ? 'text-pot'
                  : 'text-good'
          }`}
        >
          {!hasInput
            ? '0 / 200–12,000 chars'
            : tooShort
              ? `${length} / 200 min chars`
              : `${length.toLocaleString()} / 12,000 max chars`}
        </span>
      </div>

      <textarea
        id={textareaId}
        rows={5}
        value={value}
        disabled={disabled}
        aria-invalid={tooShort || tooLong}
        aria-describedby={
          tooShort || tooLong ? `${counterId} ${validationId}` : counterId
        }
        onChange={(e) => onChange(e.target.value)}
        placeholder="Paste job title, required skills, responsibilities, and qualifications..."
        className="field-input resize-y min-h-[132px]"
      />

      {tooShort && (
        <p id={validationId} className="text-[13px] text-pot leading-snug">
          Paste at least 200 characters ({200 - length} more needed)
          {optionalClearHint
            ? ', or clear this field to search all 361 jobs.'
            : '.'}
        </p>
      )}

      {tooLong && (
        <p
          id={validationId}
          role="alert"
          className="text-[13px] text-bad leading-snug"
        >
          Shorten the job description to 12,000 characters or fewer (
          {(length - 12000).toLocaleString()} over limit).
        </p>
      )}

      {onClear && hasInput && (
        <div className="flex justify-end">
          <button
            type="button"
            disabled={disabled}
            onClick={onClear}
            className="inline-flex items-center min-h-[44px] px-3 rounded-ctrl border border-hairline bg-ground text-[13px] font-medium text-muted hover:text-ink hover:border-hairline-strong transition-colors disabled:opacity-50"
          >
            Clear job description
          </button>
        </div>
      )}
    </div>
  );
};

export default JdTextField;
