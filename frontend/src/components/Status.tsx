import { AlertCircle, CheckCircle2, LoaderCircle } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '@/lib/utils'

export function Badge({ children, tone = 'blue', className }: { children: ReactNode; tone?: string; className?: string }) {
  return <span className={cn('status-badge', `tone-${tone}`, className)}>{children}</span>
}

export function Loading({ text = '正在检测' }: { text?: string }) {
  return <div className="loading-state" role="status"><LoaderCircle className="spinner" size={22} /><span>{text}</span></div>
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return <div className="error-banner" role="alert"><AlertCircle size={18} /><span>{message}</span>{onRetry && <button onClick={onRetry}>重试</button>}</div>
}

export function CompleteBadge() {
  return <Badge tone="green"><CheckCircle2 size={13} />已完成</Badge>
}
