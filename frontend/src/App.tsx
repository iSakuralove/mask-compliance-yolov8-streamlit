import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { BarChart3, Camera, ChevronLeft, ChevronRight, CircleCheck, Cpu, FileUp, Globe2, Image, RefreshCw, Video, Zap } from 'lucide-react'
import { api, errorMessage } from '@/lib/api'
import { BrowserInferenceClient, identifyLocalModel } from '@/lib/browserInference'
import type { BrowserExecutionProvider, InferenceClient, InferenceMode, ModelInfo, ModelOption, PageId, Thresholds } from '@/lib/types'
import { Badge, ErrorBanner, Loading } from '@/components/Status'
import ImagePage from '@/pages/ImagePage'
import CameraPage from '@/pages/CameraPage'
import LivePage from '@/pages/LivePage'

const EvaluationPage = lazy(() => import('@/pages/EvaluationPage'))
const PAGES = [
  { id: 'image' as const, title: '图片检测', subtitle: '上传照片 / 选择示例 · 结果即时返回', icon: Image },
  { id: 'camera' as const, title: '拍照检测', subtitle: '调用浏览器摄像头即时拍照', icon: Camera },
  { id: 'live' as const, title: '实时媒体', subtitle: '上传视频或打开浏览器摄像头', icon: Video },
  { id: 'evaluation' as const, title: '模型评估', subtitle: '真实评测数据 / 训练曲线 / 部署对比', icon: BarChart3 },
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
  return model.device.startsWith('cuda') ? '服务端 PyTorch CUDA' : '服务端 PyTorch CPU'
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
  const [collapsed, setCollapsed] = useState(false)
  const [serverModel, setServerModel] = useState<ModelInfo | null>(null)
  const [models, setModels] = useState<ModelOption[]>([])
  const [modelSwitching, setModelSwitching] = useState(false)
  const [modelSwitchError, setModelSwitchError] = useState('')
  const [connection, setConnection] = useState<'loading' | 'ready' | 'error'>('loading')
  const [connectionError, setConnectionError] = useState('')
  const [retry, setRetry] = useState(0)
  const [thresholds, setThresholds] = useState<Thresholds>({ conf: 0.40, iou: 0.45 })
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

  const browserModels = useMemo(
    () => models.filter(model => model.browser_supported && model.available),
    [models],
  )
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
  const active = PAGES.find(item => item.id === page)!
  const selectedModelId = inferenceMode === 'browser' ? browserProfile?.model_id ?? '' : serverModel?.model_id ?? ''

  return <div className={`app-shell ${collapsed ? 'sidebar-collapsed' : ''}`}>
    <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>跳到主内容</a>
    <aside className="sidebar" aria-label="主导航">
      <div className="brand"><a href="#/image" aria-label="MASK 图片检测"><strong>{collapsed ? 'M' : 'MASK'}</strong>{!collapsed && <span>COMPLIANCE / 03</span>}</a>
        <button className="sidebar-toggle" aria-label={collapsed ? '展开侧栏' : '收起侧栏'} aria-expanded={!collapsed} onClick={() => setCollapsed(value => !value)}>{collapsed ? <ChevronRight size={19} /> : <ChevronLeft size={19} />}</button></div>
      <div className="sidebar-rule" />{!collapsed && <p className="nav-section-label">检测工作台</p>}
      <nav>{PAGES.map(item => <a key={item.id} href={`#/${item.id}`} className={`nav-item ${item.id === page ? 'active' : ''}`} aria-label={item.title} aria-current={item.id === page ? 'page' : undefined} title={item.title}>
        <item.icon size={18} />{!collapsed && <span>{item.title}</span>}</a>)}</nav>
      <div className="sidebar-rule status-rule" />{!collapsed && <p className="nav-section-label">当前推理状态</p>}
      <div className="device-status" title={deviceName(runtimeModel)}><span className={`status-dot ${runtimeReady ? 'ready' : connection === 'error' || browserStatus === 'error' ? 'error' : 'loading'}`} />
        {!collapsed && <div><strong>{inferenceMode === 'browser' ? providerLabel(browserRuntime?.provider) : connection === 'ready' ? runtimeModel?.device.startsWith('cuda') ? 'GPU 已启用' : 'CPU 已启用' : connection === 'loading' ? '连接推理服务' : '服务未连接'}</strong><p>{deviceName(runtimeModel)}</p></div>}</div>
      {!collapsed && <p className="sidebar-footnote">{inferenceMode === 'browser' ? '浏览器本地运行 · 结果不上传图片' : '本地服务运行 · PyTorch / ONNX 可切换'}</p>}
    </aside>
    <div className="workspace"><header className="app-header"><div><h1>{active.title}</h1><p>{active.subtitle}</p></div><div className="header-status">
      <label className="runtime-switcher"><span>执行位置</span><select aria-label="选择推理执行位置" value={inferenceMode} onChange={event => setInferenceMode(event.target.value as InferenceMode)}>
        <option value="server">服务端推理</option><option value="browser">浏览器本地推理</option>
      </select></label>
      <label className="model-switcher"><span>{inferenceMode === 'browser' ? '浏览器模型' : '服务端模型'}</span><select aria-label="选择推理模型" value={selectedModelId} disabled={inferenceMode === 'server' ? !serverModel || modelSwitching : !browserModels.length} onChange={event => inferenceMode === 'server' ? switchServerModel(event.target.value) : (setBrowserModelId(event.target.value), setBrowserModelFile(null))}>
        {!selectedModelId && <option value="">等待模型</option>}
        {(inferenceMode === 'browser' ? browserModels : models).map(item => <option key={item.model_id} value={item.model_id} title={item.availability_error} disabled={!item.available}>{item.short_label} · {item.class_count} 类{item.available ? '' : ' · 不可用'}</option>)}
      </select>{(modelSwitching || browserStatus === 'loading') && <RefreshCw className="model-switch-spinner" size={14} aria-label="正在加载模型" />}</label>
      {inferenceMode === 'browser' && <div className="browser-model-source"><label><span>模型来源</span><select aria-label="选择浏览器模型来源" value={browserModelSource} onChange={event => { setBrowserModelSource(event.target.value as BrowserModelSource); if (event.target.value === 'server') setBrowserModelFile(null) }}>
        <option value="server">服务端目录</option><option value="local">本地 ONNX 文件</option>
      </select></label>{browserModelSource === 'local' && <><button className="browser-file-button" onClick={() => browserModelInput.current?.click()}><FileUp size={13} />选择文件</button><input ref={browserModelInput} className="file-input" type="file" accept=".onnx,application/octet-stream" aria-label="选择本地 ONNX 模型" onChange={event => { void chooseLocalBrowserModel(event.target.files?.[0]); event.target.value = '' }} />{browserModelFile && <small title={browserModelFile.name}>{browserModelFile.name}</small>}</>}</div>}
      <Badge tone={runtimeReady ? 'green' : 'amber'}>{inferenceMode === 'browser' ? <Globe2 size={13} /> : <CircleCheck size={13} />}{runtimeReady ? inferenceMode === 'browser' ? '浏览器本地' : '本地服务' : browserStatus === 'loading' || connection === 'loading' ? '正在准备' : '服务未连接'}</Badge>
      <Badge tone="blue">{inferenceMode === 'browser' ? <Zap size={14} /> : <Cpu size={14} />}{deviceLabel(runtimeModel)}</Badge>
      {connection === 'error' && <button className="header-retry" aria-label="重新连接服务" onClick={() => setRetry(value => value + 1)}><RefreshCw size={16} /></button>}
    </div></header>
    <main id="main-content" tabIndex={-1}>
      {connectionError && <ErrorBanner message={connectionError} onRetry={() => setRetry(value => value + 1)} />}
      {browserError && inferenceMode === 'browser' && <ErrorBanner message={browserError} onRetry={() => { setBrowserError(''); if (browserModelSource === 'local') browserModelInput.current?.click() }} />}
      {modelSwitchError && <ErrorBanner message={modelSwitchError} onRetry={() => setModelSwitchError('')} />}
      <div hidden={page !== 'image'}><ImagePage model={runtimeModel} thresholds={thresholds} onThresholds={changeThresholds} ready={runtimeReady} client={inferenceClient} /></div>
      {page === 'camera' && <CameraPage model={runtimeModel} thresholds={thresholds} onThresholds={changeThresholds} ready={runtimeReady} client={inferenceClient} />}
      {page === 'live' && <LivePage model={runtimeModel} thresholds={thresholds} onThresholds={changeThresholds} ready={runtimeReady} client={inferenceClient} />}
      {page === 'evaluation' && <Suspense fallback={<Loading text="正在读取评估页面" />}><EvaluationPage ready={connection === 'ready'} /></Suspense>}
    </main></div>
  </div>
}
