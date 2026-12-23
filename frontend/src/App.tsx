import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import { BarChart3, Camera, ChevronLeft, ChevronRight, CircleCheck, Cpu, Image, RefreshCw, Video } from 'lucide-react'
import { api, errorMessage } from '@/lib/api'
import type { ModelInfo, ModelOption, PageId, Thresholds } from '@/lib/types'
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

function currentPage(): PageId {
  const id = window.location.hash.replace(/^#\/?/, '')
  return PAGES.find(page => page.id === id)?.id ?? 'image'
}

export default function App() {
  const [page, setPage] = useState<PageId>(currentPage)
  const [collapsed, setCollapsed] = useState(false)
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [models, setModels] = useState<ModelOption[]>([])
  const [modelSwitching, setModelSwitching] = useState(false)
  const [modelSwitchError, setModelSwitchError] = useState('')
  const [connection, setConnection] = useState<'loading' | 'ready' | 'error'>('loading')
  const [connectionError, setConnectionError] = useState('')
  const [retry, setRetry] = useState(0)
  const [thresholds, setThresholds] = useState<Thresholds>({ conf: 0.40, iou: 0.45 })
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
      setModel(health.model)
      setModels(catalog.models)
      setConnection('ready')
      setConnectionError('')
    }).catch(error => {
      if (controller.signal.aborted) return
      setModel(null)
      setConnection('error')
      setConnectionError(errorMessage(error))
    })
    check()
    const timer = setInterval(check, 30_000)
    return () => { clearInterval(timer); controller.abort() }
  }, [retry])

  const switchModel = useCallback(async (modelId: string) => {
    if (!model || modelId === model.model_id || modelSwitching) return
    setModelSwitching(true)
    setModelSwitchError('')
    try {
      const response = await api.selectModel(modelId)
      setModel(response.model)
      setModels(response.models)
    } catch (error) {
      setModelSwitchError(errorMessage(error))
    } finally {
      setModelSwitching(false)
    }
  }, [model, modelSwitching])

  const active = PAGES.find(item => item.id === page)!
  return <div className={`app-shell ${collapsed ? 'sidebar-collapsed' : ''}`}>
    <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>跳到主内容</a>
    <aside className="sidebar" aria-label="主导航">
      <div className="brand"><a href="#/image" aria-label="MASK 图片检测"><strong>{collapsed ? 'M' : 'MASK'}</strong>{!collapsed && <span>COMPLIANCE / 03</span>}</a>
        <button className="sidebar-toggle" aria-label={collapsed ? '展开侧栏' : '收起侧栏'} aria-expanded={!collapsed} onClick={() => setCollapsed(value => !value)}>{collapsed ? <ChevronRight size={19} /> : <ChevronLeft size={19} />}</button></div>
      <div className="sidebar-rule" />{!collapsed && <p className="nav-section-label">检测工作台</p>}
      <nav>{PAGES.map(item => <a key={item.id} href={`#/${item.id}`} className={`nav-item ${item.id === page ? 'active' : ''}`} aria-label={item.title} aria-current={item.id === page ? 'page' : undefined} title={item.title}>
        <item.icon size={18} />{!collapsed && <span>{item.title}</span>}</a>)}</nav>
      <div className="sidebar-rule status-rule" />{!collapsed && <p className="nav-section-label">本地运行状态</p>}
      <div className="device-status" title={model?.device_name ?? '等待推理服务'}><span className={`status-dot ${connection === 'ready' ? 'ready' : connection}`} />
        {!collapsed && <div><strong>{connection === 'ready' ? model?.device.startsWith('cuda') ? 'GPU 已启用' : 'CPU 已启用' : connection === 'loading' ? '连接推理服务' : '服务未连接'}</strong><p>{model?.device_name ?? '请检查后端运行状态'}</p></div>}</div>
      {!collapsed && <p className="sidebar-footnote">本地运行 · 资源离线可用</p>}
    </aside>
    <div className="workspace"><header className="app-header"><div><h1>{active.title}</h1><p>{active.subtitle}</p></div><div className="header-status">
      <label className="model-switcher"><span>推理模型</span><select aria-label="选择推理模型" value={model?.model_id ?? ''} disabled={!model || modelSwitching} onChange={event => switchModel(event.target.value)}>
        {!model && <option value="">等待模型</option>}
        {models.map(item => <option key={item.model_id} value={item.model_id} title={item.availability_error} disabled={!item.available}>{item.short_label} · {item.class_count} 类{item.available ? '' : ' · 不可用'}</option>)}
      </select>{modelSwitching && <RefreshCw className="model-switch-spinner" size={14} aria-label="正在切换模型" />}</label>
      <Badge tone={connection === 'ready' ? 'green' : 'amber'}><CircleCheck size={13} />{connection === 'ready' ? '本地运行' : connection === 'loading' ? '正在连接' : '服务未连接'}</Badge>
      <Badge tone="blue"><Cpu size={14} />{model ? model.device.startsWith('cuda') ? 'PyTorch CUDA' : 'PyTorch CPU' : '等待模型'}</Badge>
      {connection === 'error' && <button className="header-retry" aria-label="重新连接服务" onClick={() => setRetry(value => value + 1)}><RefreshCw size={16} /></button>}
    </div></header>
    <main id="main-content" tabIndex={-1}>
      {connectionError && <ErrorBanner message={connectionError} onRetry={() => setRetry(value => value + 1)} />}
      {modelSwitchError && <ErrorBanner message={modelSwitchError} onRetry={() => setModelSwitchError('')} />}
      <div hidden={page !== 'image'}><ImagePage model={model} thresholds={thresholds} onThresholds={changeThresholds} ready={connection === 'ready'} /></div>
      {page === 'camera' && <CameraPage model={model} thresholds={thresholds} onThresholds={changeThresholds} ready={connection === 'ready'} />}
      {page === 'live' && <LivePage model={model} thresholds={thresholds} onThresholds={changeThresholds} ready={connection === 'ready'} />}
      {page === 'evaluation' && <Suspense fallback={<Loading text="正在读取评估页面" />}><EvaluationPage ready={connection === 'ready'} /></Suspense>}
    </main></div>
  </div>
}
