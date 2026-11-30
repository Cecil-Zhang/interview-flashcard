import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { contentPlugin } from './scripts/vite-plugin-content.ts'

export default defineConfig({
  // Relative base works on GitHub Pages under /<repo>/ without hard-coding the repo name.
  base: './',
  plugins: [react(), contentPlugin()],
})
