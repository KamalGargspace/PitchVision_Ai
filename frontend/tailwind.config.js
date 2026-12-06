/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        display: ['Space Grotesk', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        pitch: {
          950: '#070B09',
          900: '#0B120E',
          850: '#0F1914',
          800: '#13221B',
          700: '#183526',
          600: '#1E4D35',
          500: '#22C55E',
          400: '#39FF88',
        },
        carbon: {
          950: '#07090B',
          900: '#0C1014',
          850: '#11161C',
          800: '#171E26',
          700: '#222C38',
        },
      },
      boxShadow: {
        'pitch-sm': '0 0 0 1px rgba(57, 255, 136, 0.14), 0 8px 24px -8px rgba(0, 0, 0, 0.65)',
        'pitch-card': '0 10px 30px -12px rgba(0, 0, 0, 0.75)',
      },
    },
  },
  plugins: [],
};
