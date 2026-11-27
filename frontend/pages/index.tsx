import React from 'react';
import Head from 'next/head';
import Link from 'next/link';
import Header from '../components/Header';
import Hero from '../components/Hero';
import Footer from '../components/Footer';

// The seven V3.1 rule checks and their points (configs/scorer; 100 in total).
const WEIGHTS = [
  { axis: 'Skills', weight: 30 },
  { axis: 'Job title', weight: 20 },
  { axis: 'Experience', weight: 15 },
  { axis: 'Education', weight: 10 },
  { axis: 'Industry', weight: 10 },
  { axis: 'Location', weight: 8 },
  { axis: 'Salary', weight: 7 },
];

// A second real run (saved run 17, job jd_096): checked dimensions, the CV lines quoted as evidence, skills found and not found.
const EXAMPLE_SCORES = [
  { axis: 'Skills', score: 24 },
  { axis: 'Job title', score: 100 },
  { axis: 'Experience', score: 100 },
  { axis: 'Education', score: 100 },
  { axis: 'Industry', score: 100 },
];
const NOT_CHECKED = ['location', 'salary'];
const EVIDENCE = [
  { axis: 'Job title', quote: 'Senior Accountant' },
  { axis: 'Experience', quote: 'June 2011 to Current' },
  { axis: 'Education', quote: 'Bachelor of Business Administration' },
];
const FOUND = ['tax accounting', 'Excel'];
const NOT_FOUND = ['IFRS certification', 'general accountant', 'Word', 'inventory aging', 'inventory control'];

const STEPS = [
  {
    title: 'It reads your CV',
    body: 'A language model fine-tuned for CVs pulls out your roles, skills, degree and dates, with the line each skill was found in.',
  },
  {
    title: 'It shortlists 20 jobs',
    body: 'A search by meaning and by keyword narrows the 361 postings to the 20 closest to your CV. A job you paste skips this step.',
  },
  {
    title: 'It scores each job',
    body: 'Seven checks add up to 100 points. A ranking model combines them with how close your CV and the posting read, and sorts the jobs by fit.',
  },
];

const LIMITS = [
  {
    title: 'A ranking, not a hiring decision',
    body: 'Use it to choose where to apply and what to add to your CV. No employer sees your results.',
  },
  {
    title: 'Public job postings',
    body: 'The 361 postings were collected from the public pages of CareerViet and ITviec. Matchly is not affiliated with either site.',
  },
  {
    title: 'What it cannot check',
    body: 'When a posting leaves out salary, degree or location, that check is marked as not scored instead of guessed.',
  },
  {
    title: 'How long it takes',
    body: 'Reading a new CV takes 20 to 60 seconds. The same CV again takes about 17 seconds, mostly to write the explanations.',
  },
];

const HomePage: React.FC = () => (
  <>
    <Head>
      <title>Matchly: find the jobs your CV fits</title>
      <meta
        name="description"
        content="Upload your CV and Matchly ranks 361 job postings collected from CareerViet and ITviec, or scores it against a job you paste, quoting the CV lines behind every score."
      />
    </Head>

    <div className="min-h-screen flex flex-col bg-ground text-body">
      <Header />

      <main id="main-content" className="flex-1">
        <Hero />

        <section
          id="evidence"
          aria-labelledby="evidence-heading"
          className="min-h-[100svh] flex flex-col justify-center py-20 sm:py-28 border-t border-hairline bg-card"
        >
          <div className="wrap grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-10 items-start">
            <div className="lg:col-span-5 space-y-5 max-w-[520px]">
              <h2 id="evidence-heading" className="text-[30px] sm:text-[40px] leading-[1.1]">
                Every score comes with its evidence
              </h2>
              <p className="text-[17px] leading-[1.65]">
                Each job in your results shows its fit out of 100, a verdict, the
                lines of your CV each check was based on, and the skills the job
                asks for that your CV does not show.
              </p>
              <p className="text-[17px] leading-[1.65]">
                A short explanation, in the language of your CV, is written from
                the scores and checked against them before you see it.
              </p>
            </div>

            <article
              aria-label="Example result for one job"
              className="lg:col-span-7 bg-ground border border-hairline rounded-[14px] p-6 sm:p-8 space-y-6"
            >
              <header className="flex items-start justify-between gap-6">
                <div className="min-w-0">
                  <h3 className="text-[21px] leading-snug">Kế toán tổng hợp (Senior General Accountant)</h3>
                  <p className="text-[14px] text-muted mt-1">Potential fit</p>
                </div>
                <p className="text-[40px] font-semibold text-ink leading-none tabular-nums shrink-0">
                  86<span className="text-[16px] text-muted font-medium">/100</span>
                </p>
              </header>

              <dl className="space-y-2.5">
                {EXAMPLE_SCORES.map((s) => (
                  <div key={s.axis} className="grid grid-cols-[100px_1fr_36px] items-center gap-4 text-[14px]">
                    <dt className="text-ink font-medium">{s.axis}</dt>
                    <dd className="h-1.5 rounded-full bg-surface overflow-hidden">
                      <div className="h-full rounded-full bg-[var(--accent)]" style={{ width: `${s.score}%` }} />
                    </dd>
                    <dd className="text-right tabular-nums text-ink">{s.score}</dd>
                  </div>
                ))}
              </dl>
              <p className="text-[14px] text-muted">
                Not scored, because the posting does not say: {NOT_CHECKED.join(' and ')}.
              </p>

              <ul className="space-y-2 border-t border-hairline pt-5">
                {EVIDENCE.map((e) => (
                  <li key={e.axis} className="grid grid-cols-[100px_1fr] gap-4 items-baseline">
                    <span className="text-[14px] text-muted">{e.axis}</span>
                    <span className="doc-text text-[17px]">
                      <span className="hl">{e.quote}</span>
                    </span>
                  </li>
                ))}
              </ul>

              <div className="border-t border-hairline pt-5 space-y-1.5 text-[15px] leading-[1.6]">
                <p>
                  <span className="text-ink font-medium">Found in your CV:</span> {FOUND.join(', ')}
                </p>
                <p>
                  <span className="text-ink font-medium">Not found:</span>{' '}
                  {NOT_FOUND.map((s, i) => (
                    <React.Fragment key={s}>
                      <span className="underline decoration-[var(--bad)] decoration-dashed underline-offset-[3px]">{s}</span>
                      {i < NOT_FOUND.length - 1 ? ', ' : ''}
                    </React.Fragment>
                  ))}
                </p>
              </div>
            </article>
          </div>
        </section>

        <section
          id="scoring"
          aria-labelledby="scoring-heading"
          className="min-h-[100svh] flex flex-col justify-center py-20 sm:py-28 border-t border-hairline"
        >
          <div className="wrap space-y-12">
            <div className="max-w-[640px] space-y-4">
              <h2 id="scoring-heading" className="text-[30px] sm:text-[40px] leading-[1.1]">
                How Matchly scores a job
              </h2>
              <p className="text-[17px] leading-[1.65]">
                Three steps, each one you can inspect in the results.
              </p>
            </div>

            <ol className="grid grid-cols-1 md:grid-cols-3 gap-10 md:gap-8">
              {STEPS.map((step, i) => (
                <li key={step.title} className="border-t-2 border-ink pt-5 space-y-3">
                  <p className="text-[14px] text-muted">Step {i + 1}</p>
                  <h3 className="text-[21px] leading-snug">{step.title}</h3>
                  <p className="text-[16px] leading-[1.65]">{step.body}</p>
                </li>
              ))}
            </ol>

            <div className="space-y-4">
              <h3 className="text-[18px]">The seven checks, out of 100 points</h3>
              <div className="flex h-12 rounded-[8px] overflow-hidden" role="img" aria-label={WEIGHTS.map((w) => `${w.axis} ${w.weight}`).join(', ')}>
                {WEIGHTS.map((w, i) => (
                  <div
                    key={w.axis}
                    className="h-full flex items-center justify-start pl-3 text-[13px] font-semibold text-white tabular-nums border-r border-[var(--card)] last:border-r-0"
                    style={{ width: `${w.weight}%`, backgroundColor: `color-mix(in srgb, var(--accent) ${100 - i * 11}%, var(--ink))` }}
                  >
                    {w.weight}
                  </div>
                ))}
              </div>
              <div className="hidden md:flex text-[13px]" aria-hidden="true">
                {WEIGHTS.map((w) => (
                  <span key={w.axis} className="pl-3 text-ink font-medium truncate" style={{ width: `${w.weight}%` }}>
                    {w.axis}
                  </span>
                ))}
              </div>
              <ul className="flex md:hidden flex-wrap gap-x-6 gap-y-2 text-[14px]">
                {WEIGHTS.map((w) => (
                  <li key={w.axis}>
                    <span className="text-ink font-medium">{w.axis}</span>{' '}
                    <span className="text-muted tabular-nums">{w.weight}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>

        <section
          id="limits"
          aria-labelledby="limits-heading"
          className="py-20 sm:py-28 border-t border-hairline bg-card"
        >
          <div className="wrap grid grid-cols-1 lg:grid-cols-12 gap-12 lg:gap-10">
            <div className="lg:col-span-4 space-y-6">
              <h2 id="limits-heading" className="text-[30px] sm:text-[40px] leading-[1.1]">
                What to keep in mind
              </h2>
              <Link href="/help" className="text-link text-[16px]">
                Read the usage guide
              </Link>
            </div>
            <dl className="lg:col-span-8 grid grid-cols-1 sm:grid-cols-2 gap-x-10 gap-y-8">
              {LIMITS.map((item) => (
                <div key={item.title} className="border-t border-hairline pt-5 space-y-2">
                  <dt className="text-[18px] font-semibold text-ink">{item.title}</dt>
                  <dd className="text-[16px] leading-[1.65]">{item.body}</dd>
                </div>
              ))}
            </dl>
          </div>
        </section>
      </main>

      <Footer />
    </div>
  </>
);

export default HomePage;
