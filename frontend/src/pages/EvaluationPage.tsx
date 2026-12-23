import { useEffect, useState } from 'react'
import { Download, ExternalLink, Info } from 'lucide-react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, errorMessage } from '@/lib/api'
import { CLASSES, percent } from '@/lib/classes'
import type { EvaluationData } from '@/lib/types'
import { Badge, ErrorBanner, Loading } from '@/components/Status'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'

const ASSET_LABELS: Record<string, string> = {
  'unified_training_curves_cn.png': '中文训练曲线',
  'before_after_comparison_cn.png': '重训前后对比图',
  'unified_val_batch0_pred.jpg': '街拍验证集预测',
  'unified_confusion_matrix.svg': '混淆矩阵',
  'unified_f1_curve.svg': 'F1 曲线',
  'unified_pr_curve.svg': 'Precision–Recall 曲线',
  'unified_results.svg': '训练结果图',
}

export default function EvaluationPage({ ready }: { ready: boolean }) {
  const [data, setData] = useState<EvaluationData | null>(null)
  const [error, setError] = useState('')
  const [retry, setRetry] = useState(0)
  const [dataset, setDataset] = useState('val_kaggle')
  const [engine, setEngine] = useState('pt')
  const [assetName, setAssetName] = useState('unified_training_curves_cn.png')

  useEffect(() => {
    if (!ready) return
    const controller = new AbortController()
    setError('')
    api.evaluation(controller.signal).then(data => { if (!controller.signal.aborted) setData(data) })
      .catch(error => { if (!controller.signal.aborted) setError(errorMessage(error)) })
    return () => controller.abort()
  }, [ready, retry])

  if (error) return <ErrorBanner message={error} onRetry={() => setRetry(value => value + 1)} />
  if (!data) return <Loading text={ready ? '正在读取历史评估报告' : '等待推理服务连接'} />
  const evaluation = data.evaluations.find(item => item.dataset === dataset && item.engine === engine)!
  const asset = data.assets.find(item => item.name === assetName)
  const metrics = [
    { label: 'Precision', value: evaluation.metrics.precision, tone: 'blue' },
    { label: 'Recall', value: evaluation.metrics.recall, tone: 'green' },
    { label: 'mAP@0.5', value: evaluation.metrics.mAP50, tone: 'purple' },
    { label: 'mAP@0.5:0.95', value: evaluation.metrics.mAP50_95, tone: 'amber' },
  ]

  return <div className="evaluation-page">
    <section className="panel evaluation-intro"><div><h2>模型训练与部署评估</h2><p>重训前后跨数据集量化对比 · 当前数据来自本地真实评测报告</p></div><Badge tone="green">{data.hardware.gpu.replace('NVIDIA GeForce ', '')} · CUDA {data.hardware.cuda}</Badge></section>
    <section className="panel comparison-panel"><div className="panel-heading"><h2>重训前后跨数据集量化评测</h2><span className="historical-label">历史评测</span></div>
      <div className="table-scroll"><table className="comparison-table"><thead><tr><th>模型版本</th><th>推理引擎</th><th>类别数</th><th>街拍指标</th><th>独立人像指标</th><th>单帧 GPU</th></tr></thead>
        <tbody>{data.comparison.map(row => <tr key={row.id} className={row.recommended ? 'recommended-row' : ''}>
          <td>{row.label}</td><td>{row.engine}</td><td>{row.class_count} 类</td>
          <td><strong>{row.metric_name === 'F1' ? 'F1 ' : ''}{percent(row.street.value)}</strong><small>{row.street.dataset} · {row.street.images} 张</small></td>
          <td><strong>{row.metric_name === 'F1' ? 'F1 ' : ''}{percent(row.portrait.value)}</strong><small>{row.portrait.images} 张</small></td>
          <td>{row.infer_ms === null ? '未记录' : `${row.infer_ms.toFixed(2)} ms`}</td>
        </tr>)}</tbody></table></div>
      <p className="comparison-note"><Info size={13} />街拍样本规模不同，原仓库记录为 F1；各行按原报告口径展示。</p>
    </section>
    <div className="evaluation-grid">
      <section className="panel class-evaluation"><div className="panel-heading"><div><h2>三分类 mAP@0.5</h2><p>{evaluation.dataset} · {evaluation.images} 张 / {evaluation.boxes} 框</p></div>
        <select aria-label="选择评估数据集" value={dataset} onChange={event => setDataset(event.target.value)}><option value="val_kaggle">街拍验证集</option><option value="test_naj">独立人像集</option></select>
      </div>
      <div className="class-bar-list">{evaluation.classes.map(item => <div className="class-bar-row" key={item.class_id}><div><span>{item.label_zh}</span><strong>{item.metrics ? percent(item.metrics.mAP50) : '未评估'}</strong></div>
        <div className="class-bar-track" role="meter" aria-label={`${item.label_zh} mAP@0.5`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={item.metrics ? item.metrics.mAP50 * 100 : undefined} aria-valuetext={item.metrics ? percent(item.metrics.mAP50) : '无标注样本，未评估'}>
          <span style={{ width: `${(item.metrics?.mAP50 ?? 0) * 100}%`, backgroundColor: CLASSES[item.class_id].color }} /></div><small>{item.boxes} 个标注框</small>
      </div>)}</div>
      </section>
      <section className="panel key-metrics"><div className="panel-heading"><div><h2>自训模型关键指标</h2><p>{evaluation.dataset} 真实评测</p></div><Tabs value={engine} onValueChange={setEngine}><TabsList className="compact-tabs"><TabsTrigger value="pt">PT</TabsTrigger><TabsTrigger value="onnx">ONNX</TabsTrigger></TabsList></Tabs></div>
        <div className="evaluation-metric-grid">{metrics.map(item => <div key={item.label} className="metric-tile"><span><i className={`dot-${item.tone}`} />{item.label}</span><strong>{percent(item.value)}</strong></div>)}</div>
        <p className="metric-source">来源 <a href="/api/v1/evaluation/sources/retrain_eval_report.json" download><ExternalLink size={13} />runs_retrain/retrain_eval_report.json</a></p>
      </section>
    </div>
    <section className="panel training-panel"><Tabs defaultValue="curves"><div className="panel-heading"><div><h2>训练曲线与验证结果</h2><p>{data.training.epochs} 轮 · 训练耗时 {(data.training.elapsed_s / 60).toFixed(1)} 分钟</p></div><TabsList className="compact-tabs"><TabsTrigger value="curves">训练曲线</TabsTrigger><TabsTrigger value="assets">评估图像</TabsTrigger><TabsTrigger value="sources">数据来源</TabsTrigger></TabsList></div>
      <TabsContent value="curves"><div className="training-charts"><div><h3>验证集指标</h3><ResponsiveContainer width="100%" height={320}><LineChart data={data.training.series} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="epoch" tickLine={false} axisLine={false} /><YAxis domain={[0, 1]} tickFormatter={value => `${Math.round(value * 100)}%`} tickLine={false} axisLine={false} width={50} /><Tooltip formatter={value => percent(Number(value))} labelFormatter={value => `Epoch ${value}`} /><Legend />
        <Line type="monotone" dataKey="map50" name="mAP@0.5" stroke="#6b52c7" dot={false} strokeWidth={2} isAnimationActive={false} /><Line type="monotone" dataKey="precision" name="Precision" stroke="#1c6bdb" dot={false} strokeWidth={2} isAnimationActive={false} /><Line type="monotone" dataKey="recall" name="Recall" stroke="#1aa36e" dot={false} strokeWidth={2} isAnimationActive={false} />
      </LineChart></ResponsiveContainer></div><div><h3>训练与验证损失</h3><ResponsiveContainer width="100%" height={320}><LineChart data={data.training.series} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="epoch" tickLine={false} axisLine={false} /><YAxis tickLine={false} axisLine={false} width={45} /><Tooltip formatter={value => Number(value).toFixed(4)} labelFormatter={value => `Epoch ${value}`} /><Legend />
        <Line type="monotone" dataKey="train_box_loss" name="Train box" stroke="#1c6bdb" dot={false} strokeWidth={2} isAnimationActive={false} /><Line type="monotone" dataKey="val_box_loss" name="Val box" stroke="#f09114" dot={false} strokeWidth={2} isAnimationActive={false} /><Line type="monotone" dataKey="train_cls_loss" name="Train cls" stroke="#1aa36e" dot={false} strokeWidth={2} isAnimationActive={false} />
      </LineChart></ResponsiveContainer></div></div><a className="source-download" href="/api/v1/evaluation/sources/training_results.csv" download><Download size={15} />下载原始训练记录 CSV</a></TabsContent>
      <TabsContent value="assets"><div className="asset-controls"><select aria-label="选择评估图像" value={assetName} onChange={event => setAssetName(event.target.value)}>{data.assets.map(item => <option value={item.name} key={item.name} disabled={!item.available}>{ASSET_LABELS[item.name] ?? item.name}</option>)}</select><a href={asset?.url} download><Download size={15} />下载图像</a></div>{asset?.available ? <img className="evaluation-asset" src={asset.url} alt={ASSET_LABELS[asset.name] ?? asset.name} /> : <p>当前素材未提供。</p>}</TabsContent>
      <TabsContent value="sources"><div className="source-records">{Object.entries(data.provenance.sources).map(([name, source]) => <div key={name}><a href={`/api/v1/evaluation/sources/${name}`} download><Download size={14} />{source.original_path}</a><code>SHA-256 {source.sha256}</code></div>)}</div></TabsContent>
    </Tabs></section>
    <section className="evaluation-notes"><h2>评估口径</h2><ul>{data.notes.map(note => <li key={note}>{note}</li>)}</ul></section>
  </div>
}
