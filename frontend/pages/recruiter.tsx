import React, { useState } from 'react';
import Head from 'next/head';
import Header from '../components/Header';
import Footer from '../components/Footer';
import PostJobForm from '../components/recruiter/PostJobForm';
import SavedJobsList from '../components/recruiter/SavedJobsList';
import ScoreCvPanel from '../components/recruiter/ScoreCvPanel';
import { useAnalysis } from '../hooks/useAnalysis';
import { useSavedJobs } from '../hooks/useSavedJobs';
import { SavedJdSummary } from '../services/api';

const RecruiterPage: React.FC = () => {
  const analysis = useAnalysis();
  const jobs = useSavedJobs();
  const [editRequest, setEditRequest] = useState<{ job: SavedJdSummary } | null>(null);

  return (
    <>
      <Head>
        <title>For recruiters: Matchly</title>
        <meta
          name="description"
          content="Save job descriptions with custom seven-dimension requirement weights and score candidate CVs against them."
        />
      </Head>

      <div className="min-h-screen flex flex-col bg-ground text-body">
        <Header />

        <main
          id="main-content"
          className="flex-1 pt-[80px] sm:pt-[100px] pb-16"
        >
          <div className="wrap space-y-8">
            <header className="space-y-2 max-w-3xl">
              <h1 className="text-[30px] sm:text-[38px] leading-[1.1] text-ink">
                Score CVs against your own job postings
              </h1>
              <p className="text-[16px] text-body leading-relaxed">
                Save a job with your own weights for the seven requirement
                checks, then score candidate CVs against it.
              </p>
            </header>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* Left Column: Section A (Post a job) + Section B (My jobs) */}
              <div className="lg:col-span-5 space-y-6 min-w-0">
                {/* Section A: Post a job */}
                <PostJobForm
                  editRequest={editRequest}
                  onEditDone={() => setEditRequest(null)}
                  onSaved={jobs.refreshSavedJds}
                />

                {/* Section B: My jobs */}
                <SavedJobsList
                  jobs={jobs.savedJds}
                  isLoading={jobs.isLoadingJds}
                  error={jobs.listError}
                  selectedId={jobs.selectedJdId}
                  onSelect={jobs.setSelectedJdId}
                  onEdit={(job) => setEditRequest({ job })}
                  onDelete={(jd) => void jobs.deleteJob(jd)}
                  deletingId={jobs.deletingId}
                  busy={analysis.isLoading}
                />
              </div>

              {/* Right Column: Section C (Score a CV against the selected job) + Results */}
              <ScoreCvPanel job={jobs.selectedJd} analysis={analysis} />
            </div>
          </div>
        </main>

        <Footer hideClosingCta />
      </div>
    </>
  );
};

export default RecruiterPage;
