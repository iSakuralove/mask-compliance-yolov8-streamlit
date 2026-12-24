import { useEffect, useRef, useState } from 'react'
import { History, Trash2 } from 'lucide-react'
import type { CameraHistoryItem } from '@/hooks/useCameraHistory'
import type { CameraRecord } from '@/lib/cameraHistory'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/Status'

const formatTime = (timestamp: number): string => new Date(timestamp).toLocaleString('zh-CN', { hour12: false })

function statusLabel(record: CameraRecord): string {
  if (record.status === 'detecting') return '检测中'
  if (record.status === 'failed') return '检测失败'
  if (record.status === 'interrupted') return '检测已中断'
  return record.summary?.total ? '已完成' : '未检出目标'
}

function HistoryItem({ item, selected, disabled, onSelect, onDelete }: {
  item: CameraHistoryItem
  selected: boolean
  disabled: boolean
  onSelect: () => void
  onDelete: () => void
}) {
  const [thumbnail, setThumbnail] = useState('')
  useEffect(() => {
    const url = URL.createObjectURL(item.record.thumbnail)
    setThumbnail(url)
    return () => URL.revokeObjectURL(url)
  }, [item.record.thumbnail])
  const { record, saveState } = item
  return <li className="camera-history-item" data-record-id={record.id}>
    <button type="button" className="camera-record-select" aria-label={'查看拍照记录 ' + formatTime(record.capturedAt)}
      aria-pressed={selected} disabled={disabled} onClick={onSelect}>
      <img src={thumbnail || undefined} alt="拍照记录缩略图" loading="lazy" />
      <span className="camera-record-time">{formatTime(record.capturedAt)}</span>
      <span className="camera-record-count">{statusLabel(record)}{record.summary && ' · ' + record.summary.total + ' 个目标'}</span>
      <span className="camera-record-model" title={record.modelLabel}>{record.modelLabel}</span>
      <span className="camera-record-save" data-saved={saveState === 'saved'}>{saveState === 'saved' ? '已保存' : saveState === 'saving' ? '保存中' : '未保存'}</span>
    </button>
    <button type="button" className="camera-record-delete" aria-label={'删除拍照记录 ' + formatTime(record.capturedAt)} title="删除这条记录"
      disabled={disabled} onClick={onDelete}><Trash2 size={14} /></button>
  </li>
}

export function CameraHistory({ items, selectedId, loading, disabled, onSelect, onDelete, onClear }: {
  items: CameraHistoryItem[]
  selectedId: string
  loading: boolean
  disabled: boolean
  onSelect: (item: CameraHistoryItem) => void
  onDelete: (id: string) => Promise<boolean>
  onClear: () => Promise<boolean>
}) {
  const list = useRef<HTMLUListElement>(null)
  const [confirmation, setConfirmation] = useState<{ id: string } | 'all' | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [deletionError, setDeletionError] = useState('')
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const strip = list.current
    const active = strip?.querySelector<HTMLButtonElement>('.camera-record-select[aria-pressed=true]')
    if (!strip || !active) return
    const bounds = active.getBoundingClientRect()
    const left = bounds.left - strip.getBoundingClientRect().left + strip.scrollLeft - (strip.clientWidth - bounds.width) / 2
    strip.scrollTo({ left, behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
  }, [selectedId, items.length])
  useEffect(() => {
    setDeletionError('')
    if (confirmation && !dialog.current?.open) dialog.current?.showModal()
    if (!confirmation && dialog.current?.open) dialog.current.close()
  }, [confirmation])
  const confirmDelete = async (): Promise<void> => {
    if (!confirmation || deleting) return
    setDeleting(true)
    try {
      const removed = confirmation === 'all' ? await onClear() : await onDelete(confirmation.id)
      if (removed) setConfirmation(null)
      else setDeletionError(confirmation === 'all' ? '清空失败，记录已保留。请重试或取消。' : '删除失败，记录已保留。请重试或取消。')
    } finally {
      setDeleting(false)
    }
  }
  return <section className="panel camera-history" aria-label="拍照检测记录">
    <div className="panel-heading"><div><h2><History size={18} />拍照记录</h2><p>保存在当前浏览器 · 选择记录查看结果</p></div>
      <div className="camera-history-actions"><Badge tone="neutral">{items.length} 条记录</Badge>
        <button type="button" className="text-action" disabled={disabled || items.length === 0} onClick={() => setConfirmation('all')}><Trash2 size={14} />清空记录</button>
      </div>
    </div>
    {items.length > 0 ? <>
      <ul ref={list} className="camera-history-list" aria-label="横向滚动拍照记录">{items.map(item => <HistoryItem key={item.record.id} item={item}
        selected={selectedId === item.record.id} disabled={disabled}
        onSelect={() => onSelect(item)} onDelete={() => setConfirmation({ id: item.record.id })} />)}</ul>
    </> : <p className="camera-history-empty">{loading ? '正在读取拍照记录…' : '暂无拍照记录，拍照后会自动保留照片和检测结果。'}</p>}
    <dialog ref={dialog} className="camera-history-dialog" aria-labelledby="camera-delete-title"
      onCancel={event => { if (deleting) event.preventDefault(); else setConfirmation(null) }}>
      <h3 id="camera-delete-title">{confirmation === 'all' ? '清空全部拍照记录？' : '删除这条拍照记录？'}</h3>
      <p>{confirmation === 'all' ? '将删除当前浏览器中所有拍照照片和检测结果。' : '将删除这次拍照的照片和检测结果。'}删除后无法恢复，请先下载需要的结果。</p>
      {deletionError && <p role="alert">{deletionError}</p>}
      <div className="camera-dialog-actions"><Button type="button" variant="outline" disabled={deleting} onClick={() => setConfirmation(null)}>取消</Button>
        <Button type="button" className="camera-confirm-delete" disabled={deleting} onClick={() => { void confirmDelete() }}>{deleting ? '正在删除' : confirmation === 'all' ? '确认清空' : '确认删除'}</Button>
      </div>
    </dialog>
  </section>
}
