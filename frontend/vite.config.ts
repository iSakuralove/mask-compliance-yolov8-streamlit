import { createHash } from 'node:crypto'
import { fileURLToPath, URL } from 'node:url'
import { mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defaultClientConditions, defineConfig, loadEnv, type Plugin } from 'vite'
import { createStaticDeployment, type StaticDeployment } from './static-assets.ts'

function inferenceAssets(deployment: StaticDeployment): Plugin {
  return {
    name: 'static-inference-assets',
    configureServer(server) {
      const assets = new Map(deployment.siteAssets.map(asset => [asset.fileName, asset]))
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
      for (const asset of deployment.siteAssets) {
        this.emitFile({ type: 'asset', fileName: asset.fileName, source: asset.source })
      }
    },
    writeBundle() {
      const directory = fileURLToPath(new URL('./dist-assets/', import.meta.url))
      // 该目录只保存本次构建的上传产物，清除旧模型和旧运行时版本。
      rmSync(directory, { recursive: true, force: true })
      if (!deployment.uploadManifest) return
      for (const asset of [...deployment.externalAssets, deployment.uploadManifest]) {
        const path = join(directory, asset.fileName)
        mkdirSync(dirname(path), { recursive: true })
        writeFileSync(path, asset.source)
      }
      this.info(`对象存储交付：${deployment.externalAssets.length} 个文件，上传目录 frontend/dist-assets/。`)
    },
  }
}

export default defineConfig(({ mode }) => {
  const frontendRoot = fileURLToPath(new URL('./', import.meta.url))
  const env = loadEnv(mode, frontendRoot, 'VITE_')
  const deployment = createStaticDeployment(undefined, env.VITE_ASSET_BASE_URL)
  const runtimeAssets = [...deployment.siteAssets, ...deployment.externalAssets]
    .filter(asset => /^ort-runtime\/(?:[^/]+\/)?ort-wasm-.*\.(?:wasm|mjs)$/.test(asset.fileName))
  const ortRuntimeAssets = Object.fromEntries(runtimeAssets.map(asset => [
    basename(asset.fileName),
    {
      sha256: createHash('sha256').update(asset.source).digest('hex'),
      size_bytes: asset.source.length,
    },
  ]))
  return {
    plugins: [inferenceAssets(deployment), react(), tailwindcss()],
    define: {
      'import.meta.env.VITE_ORT_RUNTIME_BASE_URL': JSON.stringify(deployment.runtimeBaseUrl),
      'import.meta.env.VITE_ORT_RUNTIME_ASSETS': JSON.stringify(ortRuntimeAssets),
    },
    resolve: {
      alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) },
      // 使用依赖官方提供的外置入口，避免 Vite 再打包一份 Asyncify WASM。
      conditions: ['onnxruntime-web-use-extern-wasm', ...defaultClientConditions],
    },
  }
})
