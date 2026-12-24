import { useEffect, useRef, useState } from 'react'
import { cameraStorageMessage, clearCameraRecords, deleteCameraRecord, listCameraRecords, readCameraPhoto, saveCameraEntry, type CameraEntry, type CameraPhoto, type CameraRecord } from '@/lib/cameraHistory'
import type { Prediction } from '@/lib/types'

export interface CameraHistoryItem {
  record: CameraRecord
  saveState: 'saving' | 'saved' | 'failed'
}

interface SelectedEntry extends CameraEntry {
  saveState: CameraHistoryItem['saveState']
}

export function useCameraHistory() {
  const [items, setItems] = useState<CameraHistoryItem[]>([])
  const [selected, setSelected] = useState<SelectedEntry | null>(null)
  const [selectedId, setSelectedId] = useState('')
  const [loading, setLoading] = useState(true)
  const [selecting, setSelecting] = useState(false)
  const [mutating, setMutating] = useState(false)
  const [error, setError] = useState('')
  const mounted = useRef(false)
  const selectionVersion = useRef(0)
  const unsaved = useRef(new Map<string, CameraEntry>())

  const select = async (item: CameraHistoryItem | null): Promise<void> => {
    const version = ++selectionVersion.current
    setSelectedId(item?.record.id ?? '')
    setSelected(null)
    if (!item) { setSelecting(false); return }
    const local = unsaved.current.get(item.record.id)
    if (local) { setSelected({ ...local, saveState: item.saveState }); setSelecting(false); return }
    setSelecting(true)
    try {
      const photo = await readCameraPhoto(item.record.id)
      if (!mounted.current || version !== selectionVersion.current) return
      if (!photo) throw new Error('该记录的照片不可用，请删除这条记录后重新拍照。')
      setSelected({ record: item.record, photo, saveState: item.saveState })
    } catch (error) {
      if (mounted.current && version === selectionVersion.current) setError(cameraStorageMessage(error))
    } finally {
      if (mounted.current && version === selectionVersion.current) setSelecting(false)
    }
  }

  useEffect(() => {
    mounted.current = true
    let active = true
    const load = async (): Promise<void> => {
      try {
        const records = await listCameraRecords()
        if (!active) return
        const restored: CameraHistoryItem[] = records.map(record => ({
          record: record.status === 'detecting'
            ? { ...record, status: 'interrupted', error: '上次检测未完成，可使用原照片重试。' }
            : record,
          saveState: 'saved',
        }))
        setItems(restored)
        await select(restored[0] ?? null)
      } catch (error) {
        if (active) setError(cameraStorageMessage(error))
      } finally {
        if (active) setLoading(false)
      }
    }
    void load()
    return () => { active = false; mounted.current = false; selectionVersion.current += 1 }
  }, [])

  const save = async (entry: CameraEntry, activate = false): Promise<void> => {
    const id = entry.record.id
    unsaved.current.set(id, entry)
    const update = (saveState: CameraHistoryItem['saveState']): void => {
      if (!mounted.current) return
      setItems(previous => [{ record: entry.record, saveState }, ...previous.filter(item => item.record.id !== id)]
        .sort((a, b) => b.record.capturedAt - a.record.capturedAt))
      setSelected(previous => previous?.record.id === id ? { ...entry, saveState } : previous)
    }
    update('saving')
    if (activate && mounted.current) {
      selectionVersion.current += 1
      setSelectedId(id)
      setSelected({ ...entry, saveState: 'saving' })
      setSelecting(false)
    }
    try {
      await saveCameraEntry(entry)
      unsaved.current.delete(id)
      update('saved')
      if (mounted.current && unsaved.current.size === 0) setError('')
    } catch (error) {
      update('failed')
      if (mounted.current) setError('记录未保存：' + cameraStorageMessage(error))
    }
  }

  const remove = async (id: string): Promise<boolean> => {
    setMutating(true)
    try {
      await deleteCameraRecord(id)
      unsaved.current.delete(id)
      const remaining = items.filter(item => item.record.id !== id)
      if (mounted.current) {
        setItems(remaining)
        setError('')
        if (selectedId === id) await select(remaining[0] ?? null)
      }
      return true
    } catch (error) {
      if (mounted.current) setError('删除失败，记录已保留：' + cameraStorageMessage(error))
      return false
    } finally {
      if (mounted.current) setMutating(false)
    }
  }

  const clear = async (): Promise<boolean> => {
    setMutating(true)
    try {
      await clearCameraRecords()
      unsaved.current.clear()
      if (mounted.current) {
        setItems([])
        await select(null)
        setError('')
      }
      return true
    } catch (error) {
      if (mounted.current) setError('清空失败，记录已保留：' + cameraStorageMessage(error))
      return false
    } finally {
      if (mounted.current) setMutating(false)
    }
  }

  const [images, setImages] = useState<{ photo: CameraPhoto; frame: string; original: string; annotation: string } | null>(null)
  const photo = selected?.photo
  useEffect(() => {
    if (!photo) { setImages(null); return }
    const frame = URL.createObjectURL(photo.frame)
    const original = photo.original ? URL.createObjectURL(photo.original.blob) : ''
    const annotation = photo.annotation ? URL.createObjectURL(photo.annotation.blob) : ''
    setImages({ photo, frame, original, annotation })
    return () => { for (const url of [frame, original, annotation]) if (url) URL.revokeObjectURL(url) }
  }, [photo])
  const activeImages = images?.photo === photo ? images : null
  const result: Prediction | null = photo?.result && activeImages ? {
    ...photo.result,
    original: photo.original ? { mime_type: 'image/png', filename: photo.original.filename, data_url: activeImages.original } : null,
    annotation: photo.annotation ? { mime_type: 'image/png', filename: photo.annotation.filename, data_url: activeImages.annotation } : null,
  } : null

  return { items, selected, selectedId, result, frameUrl: activeImages?.frame ?? '', loading, selecting, mutating, error, select, save, remove, clear }
}
