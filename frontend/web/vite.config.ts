import {defineConfig} from 'vite'
import tailwindcss from '@tailwindcss/vite'
export default defineConfig(({command}) => ({
  base: command === 'build' ? '/workspace/' : '/',
  plugins: [tailwindcss()],
  server: {proxy: {'/api': {target: 'http://127.0.0.1:8000', rewrite: path => path.replace(/^\/api/, '')}}},
}))
