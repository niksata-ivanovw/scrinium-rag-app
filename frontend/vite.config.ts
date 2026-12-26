import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        secure: false,
        // No proxy timeout: uploading a scanned PDF can take many minutes. The API client limits its other requests.
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})