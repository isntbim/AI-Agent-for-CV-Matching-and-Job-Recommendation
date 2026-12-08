import React, { useRef } from 'react';
import { gsap, MOTION_QUERIES, useGSAP } from '../utils/gsap';

type Props = {
  items: { key: string; label: string; value: number }[];
};

/** One full-width bar split by each check's real share of the weights, so the 100% total is visible. */
const WeightShareBar: React.FC<Props> = ({ items }) => {
  const ref = useRef<HTMLDivElement>(null);
  const firstRun = useRef(true);
  const total = items.reduce((sum, item) => sum + item.value, 0);
  const pct = (value: number) => (total > 0 ? Math.round((value / total) * 100) : 0);

  useGSAP(
    () => {
      const animate = !firstRun.current && window.matchMedia(MOTION_QUERIES.canAnimate).matches;
      firstRun.current = false;
      gsap.utils.toArray<HTMLElement>('[data-share]', ref.current).forEach((el, i) => {
        const value = items[i]?.value ?? 0;
        gsap.to(el, {
          flexGrow: value,
          borderRightWidth: value > 0 && i < items.length - 1 ? 2 : 0,
          duration: animate ? 0.3 : 0,
          ease: 'power2.out',
          overwrite: 'auto',
        });
      });
    },
    { scope: ref, dependencies: [items.map((item) => item.value).join(',')] }
  );

  return (
    <div
      ref={ref}
      role="img"
      aria-label={`Weight shares: ${items.map((item) => `${item.label} ${pct(item.value)}%`).join(', ')}`}
      className="flex h-2.5 w-full overflow-hidden rounded-full bg-surface"
    >
      {items.map((item, i) => (
        <div
          key={item.key}
          data-share
          title={`${item.label} ${pct(item.value)}%`}
          // flexGrow is driven by GSAP only; React keeps it static (1) so it never fights the tween
          // slot colours live in globals.css (--w-1..7)
          style={{ flexGrow: 1, flexBasis: 0, minWidth: 0, background: `var(--w-${i + 1})` }}
          className="border-r-2 border-card"
        />
      ))}
    </div>
  );
};

export default WeightShareBar;
