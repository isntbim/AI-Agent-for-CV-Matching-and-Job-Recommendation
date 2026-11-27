import React, { useRef } from 'react';
import Link from 'next/link';
import { gsap, MOTION_QUERIES, useGSAP } from '../utils/gsap';

// Example taken from a real run of the service (public CV 3.txt, job jd_156); the sheet shows only quoted lines.
const MATCHED = ['Java', 'SQL', 'Git', 'TypeScript', 'Angular'];
const MISSING = ['Docker', 'Redis'];

const Hero: React.FC = () => {
  const rootRef = useRef<HTMLElement | null>(null);

  // One moment on load: the highlighter sweeps over the evidence, then the result slip settles.
  useGSAP(
    () => {
      const mm = gsap.matchMedia();
      mm.add(MOTION_QUERIES.canAnimate, () => {
        const tl = gsap.timeline({ delay: 0.25 });
        tl.from('[data-hero-copy] > *', { y: 10, autoAlpha: 0, duration: 0.5, stagger: 0.07 })
          .from('[data-sheet]', { y: 14, autoAlpha: 0, duration: 0.55 }, 0.1)
          .fromTo(
            '[data-sweep]',
            { backgroundSize: '0% 78%' },
            { backgroundSize: '100% 78%', duration: 0.45, ease: 'power1.inOut', stagger: 0.18 },
            0.55
          )
          .from('[data-slip]', { y: 16, autoAlpha: 0, duration: 0.5, ease: 'power3.out' }, '-=0.15');
      });
      return () => mm.revert();
    },
    { scope: rootRef }
  );

  return (
    <section
      ref={rootRef}
      aria-labelledby="hero-heading"
      className="min-h-[100svh] flex items-center pt-[96px] pb-16 lg:pb-12"
    >
      <div className="wrap grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-10 items-center">
        <div data-hero-copy className="lg:col-span-6 space-y-6 max-w-[620px]">
          <h1
            id="hero-heading"
            className="text-[40px] sm:text-[54px] lg:text-[60px] leading-[1.04]"
          >
            Find the jobs your CV fits, and see the lines that prove it.
          </h1>
          <p className="text-[17px] sm:text-[19px] leading-[1.6] text-body max-w-[54ch]">
            Upload your CV and Matchly ranks 361 job postings collected from
            CareerViet and ITviec, or scores it against a job you paste. Every
            score quotes the lines of your CV it is based on.
          </p>
          <div className="flex flex-col sm:flex-row gap-3">
            <Link href="/analyze" className="btn-primary w-full sm:w-auto">
              Upload your CV
            </Link>
            <Link href="#scoring" className="btn-secondary w-full sm:w-auto">
              How scoring works
            </Link>
          </div>
          <p className="text-[14px] text-muted">
            PDF, Word or plain text, in English or Vietnamese.
          </p>
        </div>

        <div className="lg:col-span-6 relative lg:pl-6" aria-hidden="true">
          <div
            data-sheet
            className="relative bg-[var(--sheet)] border border-hairline rounded-[6px] px-7 sm:px-10 pt-7 pb-7 sm:pt-8 sm:pb-[170px] doc-text"
            style={{ boxShadow: '0 1px 0 var(--line), 0 18px 40px -24px rgba(26,31,41,0.35)' }}
          >
            <p className="text-[13px] font-sans text-muted mb-5">your-cv.pdf</p>
            <p className="text-[12px] font-sans font-semibold text-muted mb-1.5">Experience</p>
            <p className="text-[17px] sm:text-[19px] leading-[1.65] mb-5">
              Developing backend website application.{' '}
              <span data-sweep className="hl">
                RESTful web service based on Spring Boot.
              </span>
            </p>
            <p className="text-[12px] font-sans font-semibold text-muted mb-1.5">Skills</p>
            <p className="text-[17px] sm:text-[19px] leading-[1.65]">
              {MATCHED.map((s, i) => (
                <React.Fragment key={s}>
                  <span data-sweep className="hl">
                    {s}
                  </span>
                  {i < MATCHED.length - 1 ? ', ' : ''}
                </React.Fragment>
              ))}
            </p>
          </div>

          <div
            data-slip
            className="hidden sm:block absolute -bottom-6 sm:right-[-16px] sm:w-[360px] bg-card border border-hairline-strong rounded-[12px] p-5 font-sans"
            style={{ boxShadow: '0 18px 36px -20px rgba(26,31,41,0.45)' }}
          >
            <div className="flex items-start justify-between gap-4">
              <div className="min-w-0">
                <p className="text-[16px] font-semibold text-ink leading-snug">Full Stack Developer</p>
                <p className="text-[13px] text-muted mt-0.5">Good fit</p>
              </div>
              <p className="text-[28px] font-semibold text-ink leading-none tabular-nums">
                99<span className="text-[14px] text-muted font-medium">/100</span>
              </p>
            </div>
            <div className="mt-4 h-1.5 rounded-full bg-surface overflow-hidden">
              <div className="h-full w-[99%] bg-[var(--accent)] rounded-full" />
            </div>
            <p className="mt-4 text-[13.5px] leading-relaxed text-body">
              <span className="text-ink font-medium">Found in your CV:</span> {MATCHED.join(', ')}
            </p>
            <p className="mt-1 text-[13.5px] leading-relaxed text-body">
              <span className="text-ink font-medium">Not found:</span>{' '}
              {MISSING.map((s, i) => (
                <React.Fragment key={s}>
                  <span className="underline decoration-[var(--bad)] decoration-dashed underline-offset-[3px]">{s}</span>
                  {i < MISSING.length - 1 ? ', ' : ''}
                </React.Fragment>
              ))}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};

export default Hero;
