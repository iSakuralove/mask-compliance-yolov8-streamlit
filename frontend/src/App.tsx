import { useCallback, useEffect, useRef, useState } from 'react'
import { Aperture, Camera, Cpu, FileUp, Image, Moon, RefreshCw, Sun, Video } from 'lucide-react'
import { errorMessage } from '@/lib/inference'
import { loadStaticCatalog } from '@/lib/catalog'
import { BrowserInferenceClient, identifyLocalModel } from '@/lib/browserInference'
import type { BrowserExecutionProvider, ModelInfo, ModelOption, PageId, Sample, Thresholds } from '@/lib/types'
import { ErrorBanner } from '@/components/Status'
import type { VisionLayers } from '@/components/VisionStage'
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

function deviceName(model: ModelInfo | null): string {
  if (!model) return '模型准备好后即可在本机检测'
  return model.device_name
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
  const [browserClient, setBrowserClient] = useState<BrowserInferenceClient | null>(null)
  const [browserRuntime, setBrowserRuntime] = useState<{ provider: BrowserExecutionProvider; model: ModelInfo } | null>(null)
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
    loadStaticCatalog(controller.signal).then(catalog => {
      if (controller.signal.aborted) return
      setModels(catalog.models)
      setSamples(catalog.samples)
      setLocalModelProfile(null)
      setBrowserModelFile(null)
      setBrowserModelId(current => current && catalog.models.some(model => model.model_id === current) ? current : catalog.default_model_id)
      setCatalogStatus('ready')
    }).catch(error => {
      if (controller.signal.aborted) return
      setModels([])
      setSamples([])
      setCatalogStatus('error')
      setCatalogError(errorMessage(error))
    })
    return () => controller.abort()
  }, [retry])

  const browserProfile = localModelProfile?.model_id === browserModelId
    ? localModelProfile
    : models.find(model => model.model_id === browserModelId) ?? models[0]
  const browserModels = localModelProfile ? [...models, localModelProfile] : models

  useEffect(() => {
    if (!browserProfile) {
      setBrowserStatus('idle')
      setBrowserError('')
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    if (browserModelSource === 'local' && !browserModelFile) {
      setBrowserStatus('idle')
      setBrowserError('请选择符合项目三分类契约的本地 ONNX 文件。')
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    const source = browserModelSource === 'local'
      ? { kind: 'local' as const, file: browserModelFile! }
      : { kind: 'url' as const, url: browserProfile.weights_url }
    const client = new BrowserInferenceClient(browserProfile, source, samples)
    let cancelled = false
    setBrowserStatus('loading')
    setBrowserError('')
    setBrowserClient(null)
    setBrowserRuntime(null)
    client.load().then(runtime => {
      if (cancelled) {
        void client.dispose()
        return
      }
      setBrowserClient(client)
      setBrowserRuntime(runtime)
      setBrowserStatus('ready')
    }).catch(error => {
      if (cancelled) return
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

  const runtimeModel = browserRuntime?.model ?? null
  const runtimeReady = catalogStatus === 'ready' && browserStatus === 'ready' && browserClient !== null
  const activeIndex = PAGES.findIndex(item => item.id === page)
  const active = PAGES[activeIndex] ?? PAGES[0]
  const selectedModelId = browserProfile?.model_id ?? ''
  const statusState = catalogStatus === 'error' || browserStatus === 'error' ? 'error'
    : runtimeReady ? 'ready' : 'loading'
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
        <div className="engine-status" data-state={statusState} aria-label="浏览器推理状态" title={deviceName(runtimeModel)}>
          <span className={`status-dot ${statusState}`} aria-hidden="true" />
          <span className="engine-copy"><strong>{statusState === 'error' ? '模型加载失败' : browserModelSource === 'local' && !browserModelFile ? '请选择本地模型' : providerLabel(browserRuntime?.provider)}</strong><span>{deviceName(runtimeModel)}</span></span>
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
          <div className="model-switcher"><Cpu size={16} strokeWidth={1.65} /><span>浏览器模型</span>
            <Select
              aria-label="选择推理模型"
              value={selectedModelId}
              placeholder="等待模型"
              disabled={!browserModels.length}
              onValueChange={next => {
                localModelSelection.current += 1
                setBrowserModelId(next)
                if (next !== localModelProfile?.model_id) {
                  setLocalModelProfile(null)
                  setBrowserModelFile(null)
                }
              }}
              options={browserModels.map(item => ({
                value: item.model_id,
                label: browserModelSource === 'local' && browserModelFile && item.model_id === selectedModelId
                  ? browserModelFile.name
                  : (item.weights_filename || item.label),
              }))}
            />{browserStatus === 'loading' && <RefreshCw className="spinner" size={14} aria-label="正在加载模型" />}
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
      {browserError && <ErrorBanner message={browserError} onRetry={() => { if (browserModelSource === 'local') browserModelInput.current?.click(); else setBrowserRetry(value => value + 1) }} />}
      <div hidden={page !== 'image'}><ImagePage {...detectionProps} samples={samples} active={page === 'image'} /></div>
      {page === 'camera' && <CameraPage {...detectionProps} />}
      {page === 'live' && <LivePage {...detectionProps} />}
    </main>
  </div>
}
