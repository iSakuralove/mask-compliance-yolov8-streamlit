import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type MouseEvent, type PointerEvent, type RefObject } from 'react'

const clamp = (value: number): number => Math.max(0, Math.min(1, value))

export function useDraggablePip(stage: RefObject<HTMLDivElement | null>, enabled: boolean, swap: () => void) {
  const controlRef = useRef<HTMLButtonElement>(null)
  const [position, setPosition] = useState({ x: 1, y: 1 })
  const [travel, setTravel] = useState({ x: 0, y: 0, width: 112, height: 63, ready: false })
  const [dragging, setDragging] = useState(false)
  const drag = useRef<{ id: number; x: number; y: number; start: typeof position; moved: boolean } | null>(null)
  const suppressClick = useRef(false)

  useEffect(() => {
    const viewport = stage.current
    const control = controlRef.current
    if (!enabled || !viewport || !control) { setDragging(false); return }
    const measure = (): void => setTravel({
      x: Math.max(0, viewport.clientWidth - control.offsetWidth - 24),
      y: Math.max(0, viewport.clientHeight - control.offsetHeight - 24),
      width: control.offsetWidth,
      height: control.offsetHeight,
      ready: true,
    })
    const observer = new ResizeObserver(measure)
    observer.observe(viewport)
    observer.observe(control)
    measure()
    return () => { observer.disconnect(); drag.current = null }
  }, [stage, enabled])

  const onPointerDown = (event: PointerEvent<HTMLButtonElement>): void => {
    if (!event.isPrimary || event.button !== 0) return
    suppressClick.current = false
    drag.current = { id: event.pointerId, x: event.clientX, y: event.clientY, start: position, moved: false }
    event.currentTarget.setPointerCapture(event.pointerId)
  }
  const onPointerMove = (event: PointerEvent<HTMLButtonElement>): void => {
    const current = drag.current
    if (!current || current.id !== event.pointerId) return
    const dx = event.clientX - current.x
    const dy = event.clientY - current.y
    // fix: 点击与拖动分开，拖动结束后不得交换主画面。
    if (!current.moved && Math.hypot(dx, dy) < 5) return
    current.moved = true
    setDragging(true)
    setPosition({
      x: clamp(current.start.x + (travel.x ? dx / travel.x : 0)),
      y: clamp(current.start.y + (travel.y ? dy / travel.y : 0)),
    })
  }
  const finish = (event: PointerEvent<HTMLButtonElement>, cancelled = false): void => {
    if (drag.current?.id !== event.pointerId) return
    suppressClick.current = cancelled || drag.current.moved
    drag.current = null
    setDragging(false)
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
  }
  const onClick = (event: MouseEvent<HTMLButtonElement>): void => {
    if (event.detail > 0 && suppressClick.current) { suppressClick.current = false; return }
    suppressClick.current = false
    swap()
  }
  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>): void => {
    const step = event.shiftKey ? 40 : 10
    const dx = event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0
    const dy = event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0
    if (!dx && !dy) return
    event.preventDefault()
    setPosition(previous => ({
      x: clamp(previous.x + (travel.x ? dx / travel.x : 0)),
      y: clamp(previous.y + (travel.y ? dy / travel.y : 0)),
    }))
  }
  const style = travel.ready ? {
    '--camera-pip-left': 12 + position.x * travel.x + 'px',
    '--camera-pip-top': 12 + position.y * travel.y + 'px',
    '--camera-pip-right': 'auto',
    '--camera-pip-bottom': 'auto',
    '--camera-pip-width': travel.width + 'px',
    '--camera-pip-height': travel.height + 'px',
  } as CSSProperties : undefined

  return {
    style,
    controls: {
      ref: controlRef, onPointerDown, onPointerMove, onPointerUp: (event: PointerEvent<HTMLButtonElement>) => finish(event),
      onPointerCancel: (event: PointerEvent<HTMLButtonElement>) => finish(event, true),
      onLostPointerCapture: (event: PointerEvent<HTMLButtonElement>) => finish(event, true),
      onClick, onKeyDown, 'data-dragging': dragging,
    },
  }
}
