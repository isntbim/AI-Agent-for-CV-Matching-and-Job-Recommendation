/** @type {import('tailwindcss').Config} */
module.exports = {
  darkMode: 'class',
  content: [
    './pages/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"Be Vietnam Pro"', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['"Be Vietnam Pro"', 'system-ui', '-apple-system', 'sans-serif'],
        // former monospace data labels now use the interface face with tabular figures (see globals.css)
        mono: ['"Be Vietnam Pro"', 'system-ui', '-apple-system', 'sans-serif'],
        serif: ['"Source Serif 4"', 'Georgia', 'serif'],
        logo: ['"Manrope"', 'system-ui', 'sans-serif'],
      },
      colors: {
        ground: 'var(--bg)',
        surface: 'var(--surface)',
        card: 'var(--card)',
        frag: 'var(--frag)',
        ink: 'var(--ink)',
        body: 'var(--text)',
        muted: 'var(--muted)',
        hairline: {
          DEFAULT: 'var(--line)',
          strong: 'var(--line-strong)',
        },
        accent: {
          DEFAULT: 'var(--accent)',
          hover: 'var(--accent-hover)',
          ink: 'var(--accent-ink)',
          soft: 'var(--accent-soft)',
          text: 'var(--accent-text)',
          line: 'var(--accent-line)',
        },
        good: {
          DEFAULT: 'var(--good)',
          bg: 'var(--good-bg)',
          line: 'var(--good-line)',
        },
        pot: {
          DEFAULT: 'var(--pot)',
          bg: 'var(--pot-bg)',
          line: 'var(--pot-line)',
        },
        bad: {
          DEFAULT: 'var(--bad)',
          bg: 'var(--bad-bg)',
          line: 'var(--bad-line)',
        },
      },
      borderRadius: {
        bento: '20px',
        panel: '12px',
        ctrl: '8px',
      },
    },
  },
  plugins: [],
}
