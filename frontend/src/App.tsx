import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Aperture, Camera, Cpu, FileUp, Image, RefreshCw, Video } from 'lucide-react'
import { api, errorMessage } from '@/lib/api'
import { BrowserInferenceClient, identifyLocalModel } from '@/lib/browserInference'
import type { BrowserExecutionProvider, InferenceClient, InferenceMode, ModelInfo, ModelOption, PageId, Thresholds } from '@/lib/types'
import { ErrorBanner } from '@/components/Status'
import type { VisionLayers } from '@/components/VisionStage'
import ImagePage from '@/pages/ImagePage'
import CameraPage from '@/pages/CameraPage'
import LivePage from '@/pages/LivePage'

const PAGES = [
  { id: 'image' as const, title: '图片检测', icon: Image },
  { id: 'camera' as const, title: '拍照检测', icon: Camera },
  { id: 'live' as const, title: '实时媒体', icon: Video },
]

type BrowserModelSource = 'server' | 'local'
type BrowserStatus = 'idle' | 'loading' | 'ready' | 'error'

function currentPage(): PageId {
  const id = window.location.hash.replace(/^#\/?/, '')
  return PAGES.find(page => page.id === id)?.id ?? 'image'
}

function deviceLabel(model: ModelInfo | null): string {
  if (!model) return '等待模型'
  if (model.device === 'webgpu') return '浏览器 WebGPU'
  if (model.device === 'wasm') return '浏览器 WASM CPU'
  return model.device.startsWith('cuda') ? `${model.engine} · CUDA` : `${model.engine} · CPU`
}

function deviceName(model: ModelInfo | null): string {
  if (!model) return '请检查推理服务状态'
  return model.device_name
}

function providerLabel(provider: BrowserExecutionProvider | undefined): string {
  return provider === 'webgpu' ? 'WebGPU 已启用' : provider === 'wasm' ? 'WASM CPU 已启用' : '浏览器模型加载中'
}

export default function App() {
  const [page, setPage] = useState<PageId>(currentPage)
  const [serverModel, setServerModel] = useState<ModelInfo | null>(null)
  const [models, setModels] = useState<ModelOption[]>([])
  const [modelSwitching, setModelSwitching] = useState(false)
  const [modelSwitchError, setModelSwitchError] = useState('')
  const [connection, setConnection] = useState<'loading' | 'ready' | 'error'>('loading')
  const [connectionError, setConnectionError] = useState('')
  const [retry, setRetry] = useState(0)
  const [thresholds, setThresholds] = useState<Thresholds>({ conf: 0.40, iou: 0.45 })
  const [layers, setLayers] = useState<VisionLayers>({ scan: true, grid: false, labels: true })
  const [inferenceMode, setInferenceMode] = useState<InferenceMode>('server')
  const [browserModelId, setBrowserModelId] = useState('')
  const [browserModelSource, setBrowserModelSource] = useState<BrowserModelSource>('server')
  const [browserModelFile, setBrowserModelFile] = useState<File | null>(null)
  const [browserStatus, setBrowserStatus] = useState<BrowserStatus>('idle')
  const [browserError, setBrowserError] = useState('')
  const [browserClient, setBrowserClient] = useState<BrowserInferenceClient | null>(null)
  const [browserRuntime, setBrowserRuntime] = useState<{ provider: BrowserExecutionProvider; model: ModelInfo } | null>(null)
  const browserModelInput = useRef<HTMLInputElement>(null)
  const changeThresholds = useCallback((value: Thresholds) => setThresholds(value), [])

  useEffect(() => {
    const update = () => { setPage(currentPage()); window.scrollTo({ top: 0 }) }
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    setConnection('loading')
    const check = () => Promise.all([api.health(controller.signal), api.models(controller.signal)]).then(([health, catalog]) => {
      if (controller.signal.aborted) return
      setServerModel(health.model)
      setModels(catalog.models)
      setBrowserModelId(current => current || catalog.models.find(item => item.browser_supported && item.available)?.model_id || '')
      setConnection('ready')
      setConnectionError('')
    }).catch(error => {
      if (controller.signal.aborted) return
      setServerModel(null)
      setConnection('error')
      setConnectionError(errorMessage(error))
    })
    check()
    const timer = setInterval(check, 30_000)
    return () => { clearInterval(timer); controller.abort() }
  }, [retry])

  const browserModels = useMemo(() => models.filter(model => model.browser_supported && model.available), [models])
  const browserProfile = browserModels.find(model => model.model_id === browserModelId) ?? browserModels[0]

  useEffect(() => {
    if (inferenceMode !== 'browser') {
      setBrowserStatus('idle')
      setBrowserError('')
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    if (!browserProfile) {
      setBrowserStatus('error')
      setBrowserError('模型目录中没有可供浏览器加载的 ONNX 模型。')
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    if (browserModelSource === 'local' && !browserModelFile) {
      setBrowserStatus('idle')
      setBrowserError('请选择与模型目录 SHA-256 匹配的本地 ONNX 文件。')
      setBrowserClient(null)
      setBrowserRuntime(null)
      return
    }
    const source = browserModelSource === 'local'
      ? { kind: 'local' as const, file: browserModelFile! }
      : { kind: 'server' as const, url: browserProfile.weights_url }
    const client = new BrowserInferenceClient(browserProfile, source)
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
    browserModelId,
    browserProfile?.model_id,
    browserProfile?.weights_url,
    browserProfile?.sha256,
    browserProfile?.available,
    inferenceMode,
  ])

  const switchServerModel = useCallback(async (modelId: string) => {
    if (!serverModel || modelId === serverModel.model_id || modelSwitching) return
    setModelSwitching(true)
    setModelSwitchError('')
    try {
      const response = await api.selectModel(modelId)
      setServerModel(response.model)
      setModels(response.models)
    } catch (error) {
      setModelSwitchError(errorMessage(error))
    } finally {
      setModelSwitching(false)
    }
  }, [modelSwitching, serverModel])

  const chooseLocalBrowserModel = useCallback(async (file?: File) => {
    if (!file) return
    try {
      const profile = await identifyLocalModel(file, models)
      setBrowserModelFile(file)
      setBrowserModelId(profile.model_id)
      setBrowserModelSource('local')
      setBrowserError('')
    } catch (error) {
      setBrowserError(errorMessage(error))
    }
  }, [models])

  const runtimeModel = inferenceMode === 'browser' ? browserRuntime?.model ?? null : serverModel
  const runtimeReady = connection === 'ready' && (inferenceMode === 'server' || browserStatus === 'ready')
  const inferenceClient: InferenceClient = inferenceMode === 'browser' && browserClient ? browserClient : api
  const activeIndex = PAGES.findIndex(item => item.id === page)
  const active = PAGES[activeIndex] ?? PAGES[0]
  const selectedModelId = inferenceMode === 'browser' ? browserProfile?.model_id ?? '' : serverModel?.model_id ?? ''
  const availableModels = inferenceMode === 'browser' ? browserModels : models
  const statusState = inferenceMode === 'browser'
    ? browserStatus === 'ready' ? 'ready' : browserStatus === 'error' ? 'error' : 'loading'
    : connection
  const detectionProps = {
    model: runtimeModel,
    ready: runtimeReady,
    client: inferenceClient,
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
        <div className="engine-status" aria-label="推理服务状态" title={deviceName(runtimeModel)}>
          <span className={`status-dot ${statusState}`} aria-hidden="true" />
          <span className="engine-copy"><strong>{inferenceMode === 'browser' ? providerLabel(browserRuntime?.provider) : connection === 'ready' ? deviceLabel(runtimeModel) : connection === 'loading' ? '正在连接' : '服务未连接'}</strong><span>{deviceName(runtimeModel)}</span></span>
        </div>
        {connection === 'error' && <button className="icon-button" aria-label="重新连接服务" onClick={() => setRetry(value => value + 1)}><RefreshCw size={15} /></button>}
      </div>
    </header>
    <main id="main-content" tabIndex={-1}>
      <div className="page-heading">
        <h1>{active.title}</h1>
        <div className="page-controls">
          <label className="runtime-switcher"><span>执行位置</span><select aria-label="选择推理执行位置" value={inferenceMode} onChange={event => setInferenceMode(event.target.value as InferenceMode)}>
            <option value="server">服务端推理</option><option value="browser">浏览器本地推理</option>
          </select></label>
          <label className="model-switcher"><Cpu size={16} strokeWidth={1.65} /><span>{inferenceMode === 'browser' ? '浏览器模型' : '推理模型'}</span>
            <select aria-label="选择推理模型" value={selectedModelId} disabled={inferenceMode === 'server' ? !serverModel || modelSwitching : !availableModels.length} onChange={event => inferenceMode === 'server' ? switchServerModel(event.target.value) : (setBrowserModelId(event.target.value), setBrowserModelFile(null))}>
              {!selectedModelId && <option value="">等待模型</option>}
              {availableModels.map(item => <option key={item.model_id} value={item.model_id}>{item.short_label} · {item.class_count} 类</option>)}
            </select>{(modelSwitching || browserStatus === 'loading') && <RefreshCw className="spinner" size={14} aria-label="正在加载模型" />}
          </label>
          {inferenceMode === 'browser' && <div className="browser-model-source"><label><span>模型来源</span><select aria-label="选择浏览器模型来源" value={browserModelSource} onChange={event => { setBrowserModelSource(event.target.value as BrowserModelSource); if (event.target.value === 'server') setBrowserModelFile(null) }}>
            <option value="server">服务端目录</option><option value="local">本地 ONNX 文件</option>
          </select></label><button className="browser-file-button" onClick={() => browserModelInput.current?.click()} disabled={browserModelSource !== 'local'}><FileUp size={13} />选择文件</button><input ref={browserModelInput} className="file-input" type="file" accept=".onnx,application/octet-stream" aria-label="选择本地 ONNX 模型" onChange={event => { void chooseLocalBrowserModel(event.target.files?.[0]); event.target.value = '' }} />{browserModelFile && <small title={browserModelFile.name}>{browserModelFile.name}</small>}</div>}
        </div>
      </div>
      {connectionError && <ErrorBanner message={connectionError} onRetry={() => setRetry(value => value + 1)} />}
      {browserError && inferenceMode === 'browser' && <ErrorBanner message={browserError} onRetry={() => { setBrowserError(''); if (browserModelSource === 'local') browserModelInput.current?.click() }} />}
      {modelSwitchError && <ErrorBanner message={modelSwitchError} onRetry={() => setModelSwitchError('')} />}
      <div hidden={page !== 'image'}><ImagePage {...detectionProps} /></div>
      {page === 'camera' && <CameraPage {...detectionProps} />}
      {page === 'live' && <LivePage {...detectionProps} />}
    </main>
  </div>
}
