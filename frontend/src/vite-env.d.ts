/// <reference types="vite/client" />

interface OrtRuntimeAssetMeta {
  readonly sha256: string
  readonly size_bytes: number
}

interface ImportMetaEnv {
  /** 由构建配置根据资源交付方式生成，包含运行时整组指纹。 */
  readonly VITE_ORT_RUNTIME_BASE_URL: string
  /** 运行时 WASM/MJS 文件的 SHA-256 与字节大小，用于本地持久化缓存校验。 */
  readonly VITE_ORT_RUNTIME_ASSETS?: Record<string, OrtRuntimeAssetMeta>
}
