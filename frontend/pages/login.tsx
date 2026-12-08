import React from 'react';
import Head from 'next/head';
import Link from 'next/link';
import Header from '../components/Header';
import Footer from '../components/Footer';

// shortcut: demo placeholder only, nothing is checked or sent; add real recruiter accounts before any public use
const LoginPage: React.FC = () => (
  <>
    <Head>
      <title>Recruiter sign in | Matchly</title>
      <meta name="description" content="Recruiter sign in for Matchly (demo)." />
    </Head>

    <div className="min-h-screen flex flex-col bg-ground text-body">
      <Header />

      <main id="main-content" className="flex-1 pt-[84px] sm:pt-[108px] pb-16 flex items-center">
        <div className="wrap">
          <div className="bento-card p-8 sm:p-12 max-w-md mx-auto space-y-5">
            <h1 className="text-[28px] leading-[1.1] text-ink">Recruiter sign in</h1>
            <p className="text-[14px] text-muted">Demo only: accounts are not implemented yet.</p>

            <div className="space-y-1.5">
              <label htmlFor="login-name" className="block text-[14px] font-medium text-ink">Name</label>
              <input id="login-name" className="field-input" value="Demo Recruiter" readOnly />
            </div>
            <div className="space-y-1.5">
              <label htmlFor="login-password" className="block text-[14px] font-medium text-ink">Password</label>
              <input id="login-password" type="password" className="field-input" value="********" readOnly />
            </div>

            <Link href="/recruiter" className="btn-primary w-full">Log in</Link>
          </div>
        </div>
      </main>

      <Footer hideClosingCta />
    </div>
  </>
);

export default LoginPage;
