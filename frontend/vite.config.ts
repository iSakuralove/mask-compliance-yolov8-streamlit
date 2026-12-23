import { createReadStream, existsSync, readFileSync } from 'node:fs'
import { fileURLToPath, URL } from 'node:url'
import { join } from 'node:path'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig, loadEnv, type Plugin } from 'vite'

const ortRuntimeFiles = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
]

function onnxRuntimeAssets(): Plugin {
  const packageDist = fileURLToPath(new URL('./node_modules/onnxruntime-web/dist/', import.meta.url))
  return {
    name: 'onnxruntime-web-assets',
    configureServer(server) {
      server.middlewares.use('/ort-runtime', (request, response, next) => {
        const fileName = request.url?.replace(/^\//, '') ?? ''
        if (!ortRuntimeFiles.includes(fileName)) {
          next()
          return
        }
        const filePath = join(packageDist, fileName)
        if (!existsSync(filePath)) {
          next()
          return
        }
        response.setHeader('Cache-Control', 'public, max-age=31536000, immutable')
        response.setHeader('Content-Type', fileName.endsWith('.wasm') ? 'application/wasm' : 'text/javascript')
        createReadStream(filePath).pipe(response)
      })
    },
    generateBundle() {
      for (const fileName of ortRuntimeFiles) {
        this.emitFile({ type: 'asset', fileName: `ort-runtime/${fileName}`, source: readFileSync(join(packageDist, fileName)) })
      }
    },
  }
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const apiTarget = env.MASK_VITE_API_TARGET || env.VITE_API_TARGET || 'http://127.0.0.1:8000'
  return {
    plugins: [onnxRuntimeAssets(), react(), tailwindcss()],
    resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
    server: {
      proxy: {
        '/api': { target: apiTarget, changeOrigin: true, ws: true, secure: false },
      },
    },
  }
})
