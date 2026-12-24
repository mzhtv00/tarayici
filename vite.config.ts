import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const runtimeEnv = (globalThis as typeof globalThis & { process?: { env?: Record<string, string | undefined> } }).process?.env
const publicUrl = runtimeEnv?.VITE_PUBLIC_APP_URL
const publicHost = publicUrl?.replace(/^https?:\/\//i, '').split(/[/:?#]/)[0]

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          // Keep the shared maths and geometry module separate from the WebGL renderer.
          if (id.endsWith('/three/build/three.core.js')) return 'three-core'
        },
      },
    },
  },
  server: {
    fs: {
      deny: ['.env', '.env.*', '*.{crt,pem,key,p12}', '.npmrc', '**/.git/**', '**/backend/**'],
    },
    watch: { ignored: ['**/backend/uploads/**'] },
    allowedHosts: publicHost ? [publicHost] : [],
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
