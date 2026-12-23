import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { readdirSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { dirname, join } from 'node:path'

// pdf.js data files the PDF viewer (#19) loads at run time, emitted under pdfjs/ so
// nothing comes from a CDN: the CMaps (CJK text whose fonts are not embedded) and the
// JBIG2 / JPEG 2000 / colour-profile decoders (common in scanned PDFs), with licences.
const PDFJS = dirname(createRequire(import.meta.url).resolve('pdfjs-dist/package.json'))
const PDFJS_FILES = [
  ...readdirSync(join(PDFJS, 'cmaps')).map((f) => 'cmaps/' + f),
  ...['jbig2.wasm', 'openjpeg.wasm', 'qcms_bg.wasm', 'LICENSE_JBIG2', 'LICENSE_OPENJPEG', 'LICENSE_QCMS',
    'LICENSE_PDFJS_JBIG2', 'LICENSE_PDFJS_OPENJPEG', 'LICENSE_PDFJS_QCMS'].map((f) => 'wasm/' + f),
]
function pdfjsAssets() {
  return {
    name: 'folio-pdfjs-assets',
    apply: 'build',
    generateBundle() {
      for (const f of PDFJS_FILES) {
        this.emitFile({ type: 'asset', fileName: 'pdfjs/' + f, source: readFileSync(join(PDFJS, f)) })
      }
    },
  }
}

// The console is served by the FastAPI backend under /admin, so assets must resolve
// from /admin/assets/*. In dev, proxy the REST API to the running server.
const BACKEND = 'http://127.0.0.1:5039'

export default defineConfig({
  plugins: [react(), pdfjsAssets()],
  base: '/admin/',
  build: {
    outDir: '../static/console',
    emptyOutDir: true,
    sourcemap: false,
    // The PDF viewer's chunk (pdf.js, loaded only when a viewer opens) is ~510 kB.
    chunkSizeWarningLimit: 600,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ['react', 'react-dom', 'react-router-dom'],
          charts: ['recharts'],
        },
      },
    },
  },
  server: {
    proxy: {
      // The backend's CSRF check wants Origin to match the host it sees; changeOrigin
      // rewrites Host to BACKEND, so present the same origin.
      '/api': { target: BACKEND, changeOrigin: true, headers: { origin: BACKEND } },
    },
  },
  // Vitest reads this same config. Pure-function suites run in Node (no jsdom),
  // so the test toolchain stays minimal.
  test: {
    environment: 'node',
    include: ['src/**/*.test.{js,jsx}'],
  },
})
