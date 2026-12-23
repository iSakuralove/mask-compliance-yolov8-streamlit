import { fileURLToPath, URL } from 'node:url'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig, type Plugin } from 'vite'
import { createStaticAssets } from './static-assets.ts'

function inferenceAssets(): Plugin {
  return {
    name: 'static-inference-assets',
    configureServer(server) {
      const assets = new Map(createStaticAssets().map(asset => [asset.fileName, asset]))
      server.middlewares.use((request, response, next) => {
        const pathname = new URL(request.url ?? '/', 'http://localhost').pathname
        const base = server.config.base
        if (!pathname.startsWith(base) || !['GET', 'HEAD'].includes(request.method ?? 'GET')) {
          next()
          return
        }
        const asset = assets.get(pathname.slice(base.length))
        if (!asset) {
          next()
          return
        }
        response.setHeader('Content-Type', asset.contentType)
        response.setHeader('Content-Length', asset.source.length)
        response.setHeader('Cache-Control', asset.fileName === 'catalog.json' ? 'no-cache' : 'public, max-age=3600')
        response.end(request.method === 'HEAD' ? undefined : asset.source)
      })
    },
    generateBundle() {
      for (const asset of createStaticAssets()) {
        this.emitFile({ type: 'asset', fileName: asset.fileName, source: asset.source })
      }
    },
  }
}

export default defineConfig({
  plugins: [inferenceAssets(), react(), tailwindcss()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
})
