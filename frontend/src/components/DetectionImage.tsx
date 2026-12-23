import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import { CLASSES, percent } from '@/lib/classes'
import type { Prediction } from '@/lib/types'

function positionCaptions(layer: HTMLDivElement, captions: HTMLDivElement[]) {
  const bounds = layer.getBoundingClientRect()
  const placed: { left: number; right: number; top: number; bottom: number }[] = []
  const gap = 2
  for (const caption of captions) {
    const { left, right, height } = caption.firstElementChild!.getBoundingClientRect()
    const maxTop = Math.max(0, bounds.height - height)
    const preferred = Math.min(maxTop, Math.max(0, Number(caption.dataset.boxTop) - height - 1))
    const neighbors = placed.filter(label => label.left < right + gap && label.right > left - gap)
    const candidates = [preferred, ...neighbors.flatMap(label => [label.top - height - gap, label.bottom + gap])]
    const top = candidates
      .filter(y => y >= 0 && y <= maxTop)
      .sort((a, b) => Math.abs(a - preferred) - Math.abs(b - preferred))
      .find(y => neighbors.every(label => y + height + gap <= label.top || y >= label.bottom + gap)) ?? preferred
    caption.style.top = top + 'px'
    placed.push({ left, right, top, bottom: top + height })
  }
}

export function DetectionImage({ result, alt }: { result: Prediction; alt: string }) {
  const container = useRef<HTMLDivElement>(null)
  const overlay = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  useEffect(() => {
    if (!container.current) return
    const observer = new ResizeObserver(([entry]) => setSize({ width: entry.contentRect.width, height: entry.contentRect.height }))
    observer.observe(container.current)
    return () => observer.disconnect()
  }, [result.original])
  const scale = Math.min(size.width / result.image_width, size.height / result.image_height)
  const width = result.image_width * scale
  const height = result.image_height * scale

  useLayoutEffect(() => {
    const layer = overlay.current
    if (!layer || !width || !height) return
    const captions = Array.from(layer.querySelectorAll<HTMLDivElement>('.display-detection-caption'))
    const layout = () => positionCaptions(layer, captions)
    layout()
    const observer = new ResizeObserver(layout)
    for (const caption of captions) observer.observe(caption.firstElementChild!)
    return () => observer.disconnect()
  }, [result.detections, width, height])

  if (!result.original) return <img src={result.annotation.data_url} alt={alt} />
  return <div ref={container} className="detection-image"><img src={result.original.data_url} alt={alt} />
    <div ref={overlay} className="detection-overlay" style={{ width, height, left: (size.width - width) / 2, top: (size.height - height) / 2 }} aria-hidden="true">
      {result.detections.map((detection, index) => {
        const [x1, y1, x2, y2] = detection.bbox
        const { color } = CLASSES[detection.class_id]
        return <div key={index} className="display-detection-box" style={{ left: x1 * scale, top: y1 * scale, width: (x2 - x1) * scale, height: (y2 - y1) * scale, borderColor: color }} />
      })}
      {result.detections.map((detection, index) => {
        const [x1, y1] = detection.bbox
        const left = x1 * scale
        return <div key={index} className="display-detection-caption" data-tone={CLASSES[detection.class_id].tone}
          data-box-top={y1 * scale} style={{ '--box-left': left + 'px' } as CSSProperties}>
          <span>{detection.label_zh} {percent(detection.confidence, 1)}</span>
        </div>
      })}
    </div>
  </div>
}
