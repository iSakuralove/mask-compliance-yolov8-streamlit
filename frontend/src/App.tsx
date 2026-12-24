import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { Aperture, Camera, Cpu, FileUp, Image, Info, Moon, RefreshCw, Sun, Video } from 'lucide-react'
import { InferenceError, errorMessage } from '@/lib/inference'
import { loadStaticCatalog } from '@/lib/catalog'
import {
  BrowserInferenceClient,
  getSiteModelDownloadSnapshots,
  identifyLocalModel,
  invalidateSiteModelDownload,
  startSiteModelDownload,
  subscribeSiteModelDownloads,
  type BrowserLoadProgress,
} from '@/lib/browserInference'
import { listCachedModelDigests, readLastModelId, writeLastModelId } from '@/lib/modelCache'
import type { BrowserExecutionProvider, ModelInfo, ModelOption, PageId, Sample, Thresholds } from '@/lib/types'
import { ErrorBanner } from '@/components/Status'
import type { VisionLayers } from '@/components/VisionStage'
import { ModelDownloadControl, type ModelDownloadState } from '@/components/ui/model-download-control'
import { Select } from '@/components/ui/select'
import ImagePage from '@/pages/ImagePage'
import CameraPage from '@/pages/CameraPage'
import LivePage from '@/pages/LivePage'

const PAGES = [
  { id: 'image' as const, title: '图片检测', icon: Image },
  { id: 'camera' as const, title: '拍照检测', icon: Camera },
  { id: 'live' as const, title: '实时媒体', icon: Video },
]

type BrowserModelSource = 'site' | 'local'
type BrowserStatus = 'idle' | 'loading' | 'ready' | 'error'
type ThemeMode = 'dark' | 'light'

function initialTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem('aether-theme')
    if (saved === 'light' || saved === 'dark') return saved
  } catch {}
  return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'
}

function currentPage(): PageId {
  const id = window.location.hash.replace(/^#\/?/, '')
  return PAGES.find(page => page.id === id)?.id ?? 'image'
}

function formatModelSize(sizeBytes: number): string {
  return `${(sizeBytes / (1024 * 1024)).toFixed(1)} MB`
}

function progressPercent(progress: BrowserLoadProgress | null): number | null {
  if (!progress?.totalBytes || progress.totalBytes <= 0 || progress.loadedBytes === undefined) {
    return null
  }
  return Math.max(0, Math.min(100, Math.round((progress.loadedBytes / progress.totalBytes) * 100)))
}

function loadingStatusCopy(
  progress: BrowserLoadProgress | null,
  loadingFromCache: boolean,
  localModelSelected = false,
): { title: string; subtitle: string } {
  const percent = progressPercent(progress)
  if (progress) {
    switch (progress.stage) {
      case 'downloading_model':
        return {
          title: percent !== null ? `正在下载模型 ${percent}%` : '正在下载模型',
          subtitle: progress.loadedBytes !== undefined && progress.totalBytes
            ? `${formatModelSize(progress.loadedBytes)} / ${formatModelSize(progress.totalBytes)}`
            : '正在获取模型权重',
        }
      case 'verifying_model':
        return { title: '正在校验模型', subtitle: '核对文件 SHA-256 完整性' }
      case 'saving_cache':
        return { title: '正在写入缓存', subtitle: '写入本地缓存，下次免流量复用' }
      case 'downloading_runtime':
        if (localModelSelected) {
          return {
            title: percent !== null ? `正在首次缓存推理引擎 ${percent}%` : '正在首次缓存推理引擎',
            subtitle: progress.loadedBytes !== undefined && progress.totalBytes
              ? `本地 ONNX 已读取，缓存引擎 ${formatModelSize(progress.loadedBytes)} / ${formatModelSize(progress.totalBytes)}`
              : '本地 ONNX 已读取，只需首次缓存浏览器推理引擎',
          }
        }
        return {
          title: percent !== null ? `正在下载引擎 ${percent}%` : '正在下载推理引擎',
          subtitle: progress.loadedBytes !== undefined && progress.totalBytes
            ? `首次缓存引擎 ${formatModelSize(progress.loadedBytes)} / ${formatModelSize(progress.totalBytes)}`
            : '首次加载需缓存浏览器推理引擎',
        }
      case 'reading_cache':
        if (localModelSelected) {
          return {
            title: '正在读取本地 ONNX',
            subtitle: '使用已选择的本地文件，不下载模型权重',
          }
        }
        return {
          title: '正在从缓存加载',
          subtitle: progress.totalBytes
            ? `读取本地缓存（${formatModelSize(progress.totalBytes)}）`
            : '复用本地缓存，不消耗流量',
        }
      case 'verifying_cache':
        return { title: '正在从缓存加载', subtitle: '校验本地模型缓存完整性' }
      case 'loading_runtime':
        if (localModelSelected) {
          return loadingFromCache
            ? { title: '正在从本地缓存加载', subtitle: '本地 ONNX 已读取，复用浏览器推理引擎缓存' }
            : { title: '正在检查推理引擎缓存', subtitle: '本地 ONNX 已读取，已有引擎文件会直接复用' }
        }
        return {
          title: loadingFromCache ? '正在从缓存加载' : '正在加载推理引擎',
          subtitle: '复用本地引擎缓存，不消耗流量',
        }
      case 'initializing_session':
        return {
          title: loadingFromCache ? '正在从缓存加载' : '正在初始化模型',
          subtitle: progress.provider === 'webgpu' ? '构建 WebGPU 推理会话' : '构建 WASM CPU 推理会话',
        }
      case 'warming_up':
        return {
          title: loadingFromCache ? '正在从缓存加载' : '正在预热引擎',
          subtitle: progress.provider === 'webgpu' ? 'WebGPU 首次预热中' : 'WASM CPU 首次预热中',
        }
    }
  }
  if (loadingFromCache) {
    return { title: '正在从缓存加载', subtitle: '复用本地缓存，不消耗流量' }
  }
  return { title: '浏览器模型加载中', subtitle: '模型准备好后即可在本机检测' }
}

function deviceName(
  model: ModelInfo | null,
  options: { idle: boolean; localWaiting: boolean; loadingFromCache: boolean; loadedFromCache: boolean },
): string {
  if (model) {
    return options.loadedFromCache ? `${model.device_name} · 本地缓存` : model.device_name
  }
  if (options.localWaiting) return '选择本地 ONNX 文件后即可检测'
  if (options.idle) return '点击模型右侧下载图标后开始检测'
  if (options.loadingFromCache) return '复用本地缓存，不消耗流量'
  return '模型准备好后即可在本机检测'
}

function providerLabel(provider: BrowserExecutionProvider | undefined): string {
  return provider === 'webgpu' ? 'WebGPU 已启用' : provider === 'wasm' ? 'WASM CPU 已启用' : '浏览器模型加载中'
}

export default function App() {
  const [page, setPage] = useState<PageId>(currentPage)
  const [theme, setTheme] = useState<ThemeMode>(initialTheme)
  const [models, setModels] = useState<ModelOption[]>([])
  const [samples, setSamples] = useState<Sample[]>([])
  const [catalogStatus, setCatalogStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  const [catalogError, setCatalogError] = useState('')
  const [retry, setRetry] = useState(0)
  const [browserRetry, setBrowserRetry] = useState(0)
  const [thresholds, setThresholds] = useState<Thresholds>({ conf: 0.40, iou: 0.45 })
  const [layers, setLayers] = useState<VisionLayers>({ scan: true, grid: false, labels: true })
  const [browserModelId, setBrowserModelId] = useState('')
  const [localModelProfile, setLocalModelProfile] = useState<ModelOption | null>(null)
  const [browserModelSource, setBrowserModelSource] = useState<BrowserModelSource>('site')
  const [browserModelFile, setBrowserModelFile] = useState<File | null>(null)
  const [browserStatus, setBrowserStatus] = useState<BrowserStatus>('idle')
  const [browserError, setBrowserError] = useState('')
  const [browserProgress, setBrowserProgress] = useState<BrowserLoadProgress | null>(null)
  const [browserClient, setBrowserClient] = useState<BrowserInferenceClient | null>(null)
  const [browserRuntime, setBrowserRuntime] = useState<{ provider: BrowserExecutionProvider; model: ModelInfo; fromCache: boolean; cached: boolean } | null>(null)
  const [cachedDigests, setCachedDigests] = useState<Set<string>>(() => new Set())
  const [cacheChecked, setCacheChecked] = useState(false)
  const downloadSnapshots = useSyncExternalStore(
    subscribeSiteModelDownloads,
    getSiteModelDownloadSnapshots,
  )
  const browserModelInput = useRef<HTMLInputElement>(null)
  const localModelSelection = useRef(0)
  const changeThresholds = useCallback((value: Thresholds) => setThresholds(value), [])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('aether-theme', theme) } catch {}
    const meta = document.querySelector('meta[name="theme-color"]')
    if (meta) meta.setAttribute('content', theme === 'light' ? '#F6F8FA' : '#050608')
  }, [theme])

  useEffect(() => {
    const update = () => { setPage(currentPage()); window.scrollTo({ top: 0 }) }
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    setCatalogStatus('loading')
    setCatalogError('')
    setCacheChecked(false)
    Promise.all([
      loadStaticCatalog(controller.signal),
      listCachedModelDigests(),
    ]).then(([catalog, digests]) => {
      if (controller.signal.aborted) return
      const savedModelId = readLastModelId()
      setModels(catalog.models)
      setSamples(catalog.samples)
      setCachedDigests(digests)
      setLocalModelProfile(null)
      setBrowserModelFile(null)
      setBrowserModelId(current => {
        if (current && catalog.models.some(model => model.model_id === current)) return current
        const candidates = [
          catalog.models.find(model => model.model_id === savedModelId),
          catalog.models.find(model => model.model_id === catalog.default_model_id),
          ...catalog.models,
        ]
        const cachedModel = candidates.find(model => model && digests.has(model.sha256))
        if (cachedModel) return cachedModel.model_id
        return catalog.default_model_id
      })
      setCacheChecked(true)
      setCatalogStatus('ready')
    }).catch(error => {
      if (controller.signal.aborted) return
      setModels([])
      setSamples([])
      setCachedDigests(new Set())
      setCacheChecked(true)
      setCatalogStatus('error')
      setCatalogError(errorMessage(error))
    })
    return () => controller.abort()
  }, [retry])

  useEffect(() => {
    setCachedDigests(previous => {
      let next: Set<string> | null = null
      for (const snapshot of downloadSnapshots.values()) {
        if (snapshot.status === 'ready' && snapshot.cached && !previous.has(snapshot.sha256)) {
          if (!next) next = new Set(previous)
          next.add(snapshot.sha256)
        }
      }
      return next ?? previous
    })
  }, [downloadSnapshots])

  const browserProfile = localModelProfile?.model_id === browserModelId
    ? localModelProfile
    : models.find(model => model.model_id === browserModelId) ?? models[0]
  const browserModels = localModelProfile ? [...models, localModelProfile] : models
  const currentDownload = browserModelSource === 'site' && browserProfile
    ? downloadSnapshots.get(browserProfile.sha256) ?? null
    : null
  const currentProfileCached = Boolean(
    browserModelSource === 'site' && browserProfile && cachedDigests.has(browserProfile.sha256),
  )
  const currentDownloadActive = currentDownload?.status === 'downloading'
  const currentDownloadReady = currentDownload?.status === 'ready'
  const siteDownloadError = currentDownload?.status === 'error' ? currentDownload.error : ''
  const shouldLoadSiteModel = browserModelSource === 'site'
    && Boolean(browserProfile)
    && (currentProfileCached || currentDownloadActive || currentDownloadReady)

  useEffect(() => {
    if (!browserProfile || !cacheChecked) {
      setBrowserStatus('idle')
      setBrowserError('')
      setBrowserProgress(null)
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    if (browserModelSource === 'local' && !browserModelFile) {
      setBrowserStatus('idle')
      setBrowserError('请选择符合项目三分类契约的本地 ONNX 文件。')
      setBrowserProgress(null)
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    if (browserModelSource === 'site' && !shouldLoadSiteModel) {
      setBrowserStatus('idle')
      setBrowserError('')
      setBrowserProgress(null)
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    const source = browserModelSource === 'local'
      ? { kind: 'local' as const, file: browserModelFile! }
      : { kind: 'url' as const, url: browserProfile.weights_url, allowNetwork: false }
    const client = new BrowserInferenceClient(browserProfile, source, samples)
    let cancelled = false
    setBrowserStatus('loading')
    setBrowserError('')
    setBrowserProgress(null)
    setBrowserClient(null)
    setBrowserRuntime(null)
    client.load(progress => {
      if (!cancelled) setBrowserProgress(progress)
    }).then(runtime => {
      if (cancelled) {
        void client.dispose()
        return
      }
      if (runtime.cached) {
        setCachedDigests(previous => {
          if (previous.has(browserProfile.sha256)) return previous
          const next = new Set(previous)
          next.add(browserProfile.sha256)
          return next
        })
      }
      if (browserModelSource === 'site') {
        writeLastModelId(browserProfile.model_id)
      }
      setBrowserClient(client)
      setBrowserRuntime(runtime)
      setBrowserProgress(null)
      setBrowserStatus('ready')
    }).catch(error => {
      if (cancelled) return
      setBrowserProgress(null)
      if (error instanceof InferenceError && error.code === 'browser_model_cache_miss') {
        setCachedDigests(previous => {
          if (!previous.has(browserProfile.sha256)) return previous
          const next = new Set(previous)
          next.delete(browserProfile.sha256)
          return next
        })
        invalidateSiteModelDownload(browserProfile.sha256)
        setBrowserStatus('idle')
        setBrowserError('')
        setBrowserClient(null)
        setBrowserRuntime(null)
        void client.dispose()
        return
      }
      setBrowserStatus('error')
      setBrowserError(errorMessage(error))
      setBrowserClient(null)
      setBrowserRuntime(null)
      void client.dispose()
    })
    return () => {
      cancelled = true
      void client.dispose()
    }
  }, [
    browserModelFile,
    browserModelSource,
    browserProfile,
    cacheChecked,
    shouldLoadSiteModel,
    samples,
    browserRetry,
  ])

  const chooseLocalBrowserModel = useCallback(async (file?: File) => {
    if (!file) return
    const selection = ++localModelSelection.current
    try {
      const profile = await identifyLocalModel(file, models)
      // 用户在校验期间切换来源或选择其他模型时，不覆盖其较新的选择。
      if (selection !== localModelSelection.current) return
      setBrowserModelFile(file)
      setBrowserModelId(profile.model_id)
      setLocalModelProfile(models.some(model => model.model_id === profile.model_id) ? null : profile)
      setBrowserModelSource('local')
      setBrowserError('')
    } catch (error) {
      if (selection !== localModelSelection.current) return
      setBrowserError(errorMessage(error))
    }
  }, [models])

  const downloadSiteModel = useCallback((modelId: string) => {
    if (browserModelSource !== 'site') return
    const target = models.find(model => model.model_id === modelId)
    if (!target) return
    localModelSelection.current += 1
    setBrowserError('')
    setBrowserModelId(modelId)
    setLocalModelProfile(null)
    setBrowserModelFile(null)
    const snapshot = downloadSnapshots.get(target.sha256)
    const alreadyAvailable = cachedDigests.has(target.sha256) || snapshot?.status === 'ready'
    if (!alreadyAvailable) {
      startSiteModelDownload(target)
    } else if (modelId === browserModelId && browserStatus === 'error') {
      setBrowserRetry(value => value + 1)
    }
  }, [browserModelId, browserModelSource, browserStatus, cachedDigests, downloadSnapshots, models])

  const loadSelectedSiteModel = useCallback(() => {
    if (!browserProfile || browserModelSource !== 'site') return
    downloadSiteModel(browserProfile.model_id)
  }, [browserModelSource, browserProfile, downloadSiteModel])

  const runtimeModel = browserRuntime?.model ?? null
  const runtimeReady = catalogStatus === 'ready' && browserStatus === 'ready' && browserClient !== null
  const activeIndex = PAGES.findIndex(item => item.id === page)
  const active = PAGES[activeIndex] ?? PAGES[0]
  const selectedModelId = browserProfile?.model_id ?? ''
  const effectiveBrowserError = browserError || siteDownloadError
  const activeProgress = browserProgress ?? (currentDownloadActive ? currentDownload?.progress ?? null : null)
  const effectiveLoading = browserStatus === 'loading' || currentDownloadActive
  const siteModelDownloadState = (item: ModelOption): ModelDownloadState => {
    const itemDownload = downloadSnapshots.get(item.sha256)
    if (itemDownload?.status === 'downloading') return 'loading'
    if (item.model_id === selectedModelId && browserStatus === 'loading') return 'loading'
    if (
      cachedDigests.has(item.sha256)
      || itemDownload?.status === 'ready'
      || (item.model_id === selectedModelId && browserStatus === 'ready')
    ) {
      return 'completed'
    }
    return 'idle'
  }
  const waitingForLocalModel = browserModelSource === 'local' && !browserModelFile
  const waitingForSiteLoad = catalogStatus === 'ready'
    && cacheChecked
    && browserModelSource === 'site'
    && !effectiveLoading
    && browserStatus === 'idle'
    && !effectiveBrowserError
    && Boolean(browserProfile)
  const localModelSelected = browserModelSource === 'local' && Boolean(browserModelFile)
  const loadingFromCache = effectiveLoading && (
    activeProgress ? activeProgress.fromCache : (currentProfileCached && !currentDownloadActive)
  )
  const loadingCopy = effectiveLoading
    ? loadingStatusCopy(activeProgress, loadingFromCache, localModelSelected)
    : null
  const statusState = catalogStatus === 'error' || browserStatus === 'error' || Boolean(siteDownloadError) ? 'error'
    : runtimeReady ? 'ready'
      : catalogStatus === 'loading' || !cacheChecked || effectiveLoading ? 'loading'
        : 'idle'
  const statusTitle = statusState === 'error'
    ? '模型加载失败'
    : waitingForLocalModel
      ? '请选择本地模型'
      : waitingForSiteLoad
        ? '模型未加载'
        : loadingCopy
          ? loadingCopy.title
          : providerLabel(browserRuntime?.provider)
  const statusSubtitle = loadingCopy
    ? loadingCopy.subtitle
    : deviceName(runtimeModel, {
      idle: waitingForSiteLoad,
      localWaiting: waitingForLocalModel,
      loadingFromCache,
      loadedFromCache: Boolean(browserRuntime?.fromCache),
    })
  const activeLoadingTooltip = loadingCopy
    ? `${loadingCopy.title} · ${loadingCopy.subtitle}`
    : undefined
  const siteModelLoadingLabel = (item: ModelOption, filename: string): string => {
    if (item.model_id === selectedModelId && activeLoadingTooltip) {
      return activeLoadingTooltip
    }
    const itemDownload = downloadSnapshots.get(item.sha256)
    if (itemDownload?.status === 'downloading') {
      const copy = loadingStatusCopy(itemDownload.progress, false)
      return `${copy.title} · ${copy.subtitle}`
    }
    return `正在加载 ${filename}`
  }
  const siteModelIdleTooltip = (item: ModelOption, filename: string): string => {
    const itemDownload = downloadSnapshots.get(item.sha256)
    if (itemDownload?.status === 'error' && itemDownload.error) {
      return `下载失败：${itemDownload.error}（点击重试）`
    }
    return `点击下载 ${filename}（约 ${formatModelSize(item.size_bytes)}）`
  }
  const detectionProps = {
    model: runtimeModel,
    ready: runtimeReady,
    client: browserClient,
    thresholds,
    onThresholds: changeThresholds,
    layers,
    onLayers: setLayers,
  }

  return <div className="app-shell">
    <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>跳到主内容</a>
    <header className="app-header panel">
      <a className="brand" href="#/image" aria-label="Aether Vision 首页">
        <span className="brand-mark"><Aperture size={25} strokeWidth={1.35} /></span>
        <span className="brand-type"><strong>AETHER VISION</strong><span>YOLO 口罩合规检测</span></span>
      </a>
      <nav className="spatial-nav" aria-label="主导航">
        <span className="nav-pill" style={{ transform: `translateX(${Math.max(0, activeIndex) * 100}%)` }} aria-hidden="true" />
        {PAGES.map(item => <a key={item.id} href={`#/${item.id}`} className="nav-item" aria-current={item.id === page ? 'page' : undefined}>
          <item.icon size={16} strokeWidth={1.65} />{item.title}
        </a>)}
      </nav>
      <div className="header-status">
        <div className="engine-status" data-state={statusState} aria-label="浏览器推理状态" title={statusSubtitle}>
          <span className={`status-dot ${statusState}`} aria-hidden="true" />
          <span className="engine-copy"><strong>{statusTitle}</strong><span>{statusSubtitle}</span></span>
        </div>
        <button
          type="button"
          className="theme-toggle"
          aria-label={theme === 'light' ? '切换为暗色主题' : '切换为亮色主题'}
          title={theme === 'light' ? '切换为暗色主题' : '切换为亮色主题'}
          aria-pressed={theme === 'light'}
          onClick={() => setTheme(current => current === 'light' ? 'dark' : 'light')}
        >
          {theme === 'light' ? <Moon size={17} strokeWidth={1.75} /> : <Sun size={17} strokeWidth={1.75} />}
        </button>
        {catalogStatus === 'error' && <button className="icon-button" aria-label="重新加载目录" onClick={() => setRetry(value => value + 1)}><RefreshCw size={15} /></button>}
      </div>
    </header>
    <main id="main-content" tabIndex={-1}>
      <div className="page-heading">
        <h1>{active.title}</h1>
        <div className="page-controls">
          <div className="model-switcher"><Cpu size={16} strokeWidth={1.65} aria-hidden="true" /><span>浏览器模型</span>
            <Select
              aria-label="选择推理模型"
              value={selectedModelId}
              placeholder="等待模型"
              disabled={!browserModels.length}
              loading={browserModelSource === 'local' && browserStatus === 'loading'}
              loadingLabel="正在加载模型"
              hideCheck={browserModelSource === 'site'}
              triggerTrailing={browserModelSource === 'site' && browserProfile ? (
                <ModelDownloadControl
                  size="sm"
                  state={siteModelDownloadState(browserProfile)}
                  disabled={catalogStatus !== 'ready' || !cacheChecked}
                  onDownload={() => downloadSiteModel(browserProfile.model_id)}
                  downloadLabel="点击下载"
                  loadingLabel={siteModelLoadingLabel(browserProfile, browserProfile.weights_filename)}
                  completedLabel={`${browserProfile.weights_filename} 已下载完成`}
                  tooltip={siteModelDownloadState(browserProfile) === 'idle'
                    ? siteModelIdleTooltip(browserProfile, browserProfile.weights_filename)
                    : undefined}
                />
              ) : undefined}
              onValueChange={next => {
                localModelSelection.current += 1
                setBrowserModelId(next)
                if (next !== localModelProfile?.model_id) {
                  setLocalModelProfile(null)
                  setBrowserModelFile(null)
                }
              }}
              options={browserModels.map(item => {
                const filename = browserModelSource === 'local' && browserModelFile && item.model_id === selectedModelId
                  ? browserModelFile.name
                  : (item.weights_filename || item.label)
                const state = browserModelSource === 'site' ? siteModelDownloadState(item) : null
                return {
                  value: item.model_id,
                  label: filename,
                  trailing: state ? (
                    <ModelDownloadControl
                      size="md"
                      state={state}
                      disabled={catalogStatus !== 'ready' || !cacheChecked}
                      onDownload={() => downloadSiteModel(item.model_id)}
                      downloadLabel={`点击下载 ${filename}`}
                      loadingLabel={siteModelLoadingLabel(item, filename)}
                      completedLabel={`${filename} 已下载完成`}
                      tooltip={state === 'idle'
                        ? siteModelIdleTooltip(item, filename)
                        : undefined}
                    />
                  ) : undefined,
                }
              })}
            />
          </div>
          <div className="browser-model-source"><div className="browser-source-field"><span>模型来源</span><Select aria-label="选择浏览器模型来源" value={browserModelSource} onValueChange={next => {
            localModelSelection.current += 1
            setBrowserModelSource(next as BrowserModelSource)
            if (next === 'site') {
              setBrowserModelFile(null)
              setLocalModelProfile(null)
              setBrowserModelId(current => models.some(model => model.model_id === current) ? current : models[0]?.model_id ?? '')
            }
          }} options={[
            { value: 'site', label: '网站模型' },
            { value: 'local', label: '本地 ONNX 文件' },
          ]} /></div><button className="browser-file-button" onClick={() => browserModelInput.current?.click()} disabled={browserModelSource !== 'local' || !models.length}><FileUp size={13} />选择文件</button><input ref={browserModelInput} className="file-input" type="file" accept=".onnx,application/octet-stream" aria-label="选择本地 ONNX 模型" onChange={event => { void chooseLocalBrowserModel(event.target.files?.[0]); event.target.value = '' }} />{browserModelFile && <small title={browserModelFile.name}>{browserModelFile.name}</small>}</div>
        </div>
      </div>
      {catalogError && <ErrorBanner message={catalogError} onRetry={() => setRetry(value => value + 1)} />}
      {effectiveBrowserError && <ErrorBanner message={effectiveBrowserError} onRetry={() => { if (browserModelSource === 'local') browserModelInput.current?.click(); else loadSelectedSiteModel() }} />}
      {waitingForSiteLoad && !effectiveBrowserError && browserProfile && (
        <div className="info-banner" role="status">
          <Info size={17} />
          <span>
            当前模型尚未下载（约 {formatModelSize(browserProfile.size_bytes)}），进入页面不会自动消耗流量。点击模型右侧下载图标下载一次后，将自动缓存并在下次打开时直接应用。
          </span>
        </div>
      )}
      <div hidden={page !== 'image'}><ImagePage {...detectionProps} samples={samples} active={page === 'image'} /></div>
      {page === 'camera' && <CameraPage {...detectionProps} />}
      {page === 'live' && <LivePage {...detectionProps} />}
    </main>
  </div>
}
