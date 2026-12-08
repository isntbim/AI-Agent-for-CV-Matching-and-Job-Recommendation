// Seven-dimension SVG radar chart for one job match's rule scores.
import React, { useRef, useId } from 'react';
import { SCORE_DIMENSIONS, ScoreDimension } from '../../services/api';
import { gsap, MOTION_QUERIES, useGSAP } from '../../utils/gsap';
import { DIMENSION_LABELS } from './labels';

export interface RadarChartProps {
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

export default SevenAxisRadar;
