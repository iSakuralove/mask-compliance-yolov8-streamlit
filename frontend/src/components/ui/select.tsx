import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import { Check, ChevronDown, RefreshCw } from 'lucide-react'
import { cn } from '@/lib/utils'

export interface SelectOption {
  value: string
  label: string
  badge?: string
  disabled?: boolean
}

interface SelectProps {
  value: string
  options: SelectOption[]
  onValueChange: (value: string) => void
  disabled?: boolean
  loading?: boolean
  loadingLabel?: string
  placeholder?: string
  className?: string
  'aria-label'?: string
}

interface PopoverPosition {
  top: number
  left: number
  width: number
  maxHeight: number
  openUpward: boolean
}

export function Select({
  value,
  options,
  onValueChange,
  disabled = false,
  loading = false,
  loadingLabel = '正在加载',
  placeholder = '请选择',
  className,
  'aria-label': ariaLabel,
}: SelectProps) {
  const [open, setOpen] = useState(false)
  const [highlightedIndex, setHighlightedIndex] = useState(-1)
  const [position, setPosition] = useState<PopoverPosition | null>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const listRef = useRef<HTMLDivElement>(null)

  const selectedOption = options.find(option => option.value === value)
  const selectedIndex = options.findIndex(option => option.value === value)
  const enabledIndices = options
    .map((option, index) => (option.disabled ? -1 : index))
    .filter(index => index >= 0)

  const updatePosition = () => {
    const trigger = triggerRef.current
    if (!trigger) return
    const rect = trigger.getBoundingClientRect()
    const viewportHeight = window.innerHeight
    const viewportWidth = window.innerWidth
    const margin = 8
    const spaceBelow = viewportHeight - rect.bottom - margin
    const spaceAbove = rect.top - margin
    const openUpward = spaceBelow < 180 && spaceAbove > spaceBelow
    const maxHeight = Math.max(120, Math.min(280, openUpward ? spaceAbove - 6 : spaceBelow - 6))
    const width = Math.min(Math.max(rect.width, 148), viewportWidth - margin * 2)
    const left = Math.min(Math.max(margin, rect.left), viewportWidth - width - margin)
    const top = openUpward ? rect.top - 6 : rect.bottom + 6
    setPosition({ top, left, width, maxHeight, openUpward })
  }

  useLayoutEffect(() => {
    if (!open) return
    updatePosition()
  }, [open, options.length])

  useEffect(() => {
    if (!open) return
    const handleOutsideClick = (event: MouseEvent) => {
      const target = event.target as Node
      if (triggerRef.current?.contains(target) || listRef.current?.contains(target)) return
      setOpen(false)
    }
    const handleReposition = () => updatePosition()
    document.addEventListener('mousedown', handleOutsideClick)
    window.addEventListener('resize', handleReposition)
    window.addEventListener('scroll', handleReposition, true)
    return () => {
      document.removeEventListener('mousedown', handleOutsideClick)
      window.removeEventListener('resize', handleReposition)
      window.removeEventListener('scroll', handleReposition, true)
    }
  }, [open])

  useEffect(() => {
    if (disabled && open) setOpen(false)
  }, [disabled, open])

  useEffect(() => {
    if (!open) return
    const initial = selectedIndex >= 0 && !options[selectedIndex]?.disabled
      ? selectedIndex
      : enabledIndices[0] ?? -1
    setHighlightedIndex(initial)
  }, [open])

  const commitIndex = (index: number) => {
    const option = options[index]
    if (!option || option.disabled) return
    if (option.value !== value) onValueChange(option.value)
    setOpen(false)
    triggerRef.current?.focus()
  }

  const moveHighlight = (step: 1 | -1) => {
    if (enabledIndices.length === 0) return
    const currentPos = enabledIndices.indexOf(highlightedIndex)
    const nextPos = currentPos === -1
      ? (step === 1 ? 0 : enabledIndices.length - 1)
      : (currentPos + step + enabledIndices.length) % enabledIndices.length
    setHighlightedIndex(enabledIndices[nextPos])
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      if (!open) setOpen(true)
      else moveHighlight(1)
    } else if (event.key === 'ArrowUp') {
      event.preventDefault()
      if (!open) setOpen(true)
      else moveHighlight(-1)
    } else if (event.key === 'Home' && open) {
      event.preventDefault()
      if (enabledIndices.length) setHighlightedIndex(enabledIndices[0])
    } else if (event.key === 'End' && open) {
      event.preventDefault()
      if (enabledIndices.length) setHighlightedIndex(enabledIndices[enabledIndices.length - 1])
    } else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      if (!open) setOpen(true)
      else if (highlightedIndex >= 0) commitIndex(highlightedIndex)
    } else if (event.key === 'Escape' && open) {
      event.preventDefault()
      setOpen(false)
    } else if (event.key === 'Tab' && open) {
      setOpen(false)
    }
  }

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        role="combobox"
        aria-label={ariaLabel}
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={disabled}
        data-open={open || undefined}
        data-loading={loading || undefined}
        className={cn('custom-select-trigger', className)}
        onClick={() => !disabled && setOpen(previous => !previous)}
        onKeyDown={handleKeyDown}
      >
        <span className="custom-select-label">{selectedOption?.label ?? placeholder}</span>
        <span className="custom-select-indicators">
          {loading && <RefreshCw className="spinner custom-select-spinner" size={14} aria-label={loadingLabel} />}
          <ChevronDown className="custom-select-chevron" size={15} strokeWidth={1.85} aria-hidden="true" />
        </span>
      </button>
      {open && position && createPortal(
        <div
          ref={listRef}
          role="listbox"
          aria-label={ariaLabel}
          className="custom-select-popover"
          data-side={position.openUpward ? 'top' : 'bottom'}
          style={{
            top: position.top,
            left: position.left,
            minWidth: position.width,
            maxHeight: position.maxHeight,
          }}
        >
          {options.map((option, index) => {
            const selected = option.value === value
            const highlighted = index === highlightedIndex
            return (
              <button
                key={option.value}
                type="button"
                role="option"
                aria-label={option.label}
                aria-selected={selected}
                disabled={option.disabled}
                data-highlighted={highlighted || undefined}
                className="custom-select-option"
                onMouseEnter={() => !option.disabled && setHighlightedIndex(index)}
                onClick={() => commitIndex(index)}
              >
                <span className="custom-select-option-label">{option.label}</span>
                <span className="custom-select-option-meta">
                  {option.badge && <span className="custom-select-option-badge" aria-hidden="true">{option.badge}</span>}
                  {selected && <Check className="custom-select-check" size={14} strokeWidth={2.2} aria-hidden="true" />}
                </span>
              </button>
            )
          })}
        </div>,
        document.body,
      )}
    </>
  )
}
