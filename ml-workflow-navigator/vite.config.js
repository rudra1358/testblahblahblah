import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  base: './', // works when opened from any sub-path (e.g. GitHub Pages)
  build: {
    chunkSizeWarningLimit: 900,
    rollupOptions: {
      output: {
        manualChunks: { flow: ['@xyflow/react'], katex: ['katex'], react: ['react', 'react-dom'] },
      },
    },
  },
});
