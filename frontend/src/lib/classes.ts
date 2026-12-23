import type { ClassName } from './types'

export const CLASSES: { id: 0 | 1 | 2; name: ClassName; label: string; color: string; tone: string }[] = [
  { id: 0, name: 'with_mask', label: '已佩戴口罩', color: 'var(--green)', tone: 'green' },
  { id: 1, name: 'without_mask', label: '未佩戴口罩', color: 'var(--amber)', tone: 'amber' },
  { id: 2, name: 'mask_weared_incorrect', label: '佩戴不规范', color: 'var(--purple)', tone: 'purple' },
]

export function percent(value: number, digits = 2): string {
  return `${(value * 100).toFixed(digits)}%`
}

export function milliseconds(value: number | undefined): string {
  return value === undefined ? '—' : `${value.toFixed(1)} ms`
}
