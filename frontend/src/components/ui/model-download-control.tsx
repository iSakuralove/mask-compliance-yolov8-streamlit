import type { MouseEvent } from 'react'
import { Check, Download, Loader2 } from 'lucide-react'
import { cn } from '@/lib/utils'

export type ModelDownloadState = 'idle' | 'loading' | 'completed'

export interface ModelDownloadControlProps {
  state: ModelDownloadState
  onDownload?: () => void
  disabled?: boolean
  size?: 'sm' | 'md'
  downloadLabel?: string
  loadingLabel?: string
  completedLabel?: string
  tooltip?: string
  className?: string
}

export function ModelDownloadControl({
  state,
  onDownload,
  disabled = false,
  size = 'md',
  downloadLabel = '点击下载',
  loadingLabel = '正在下载模型',
  completedLabel = '已完成',
  tooltip,
  className,
}: ModelDownloadControlProps) {
  const iconSize = size === 'sm' ? 14 : 15

  if (state === 'completed') {
    return (
      <span
        className={cn('model-download-control', `is-${size}`, className)}
        data-state="completed"
        role="img"
        aria-label={completedLabel}
        title={tooltip ?? completedLabel}
      >
        <Check size={iconSize} strokeWidth={2.4} aria-hidden="true" />
      </span>
    )
  }

  if (state === 'loading') {
    return (
      <span
        className={cn('model-download-control', `is-${size}`, className)}
        data-state="loading"
        role="status"
        aria-label={loadingLabel}
        title={tooltip ?? loadingLabel}
      >
        <Loader2 className="spinner" size={iconSize} strokeWidth={2.1} aria-hidden="true" />
      </span>
    )
  }

  const handleClick = (event: MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation()
    if (!disabled) onDownload?.()
  }

  return (
    <button
      type="button"
      className={cn('model-download-control', `is-${size}`, className)}
      data-state="idle"
      disabled={disabled}
      aria-label={downloadLabel}
      title={tooltip ?? downloadLabel}
      onMouseDown={event => event.stopPropagation()}
      onClick={handleClick}
    >
      <Download size={iconSize} strokeWidth={2} aria-hidden="true" />
    </button>
  )
}
