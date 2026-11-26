import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  root: '.',
  publicDir: false,
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
  },
  server: {
    port: 4173,
    strictPort: true,
  },
});
