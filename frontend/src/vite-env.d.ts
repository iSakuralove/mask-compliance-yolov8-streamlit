/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** 由构建配置根据资源交付方式生成，包含运行时整组指纹。 */
  readonly VITE_ORT_RUNTIME_BASE_URL: string
}
