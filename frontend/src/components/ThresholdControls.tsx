import { Slider } from '@/components/ui/slider'
import { useId } from 'react'
import type { Thresholds } from '@/lib/types'

interface Props {
  value: Thresholds
  onChange: (value: Thresholds) => void
  disabled?: boolean
}

export function ThresholdControls({ value, onChange, disabled }: Props) {
  const id = useId()
  return <div className="threshold-controls">
    <h3 className="section-label">推理参数</h3>
    <div className="threshold-control">
      <label id={`${id}-confidence`}>Confidence <strong>{value.conf.toFixed(2)}</strong></label>
      <Slider className="threshold-slider" aria-labelledby={`${id}-confidence`} value={[value.conf]} min={0.10} max={0.95} step={0.01}
        disabled={disabled} onValueChange={([conf]) => onChange({ ...value, conf })} />
    </div>
    <div className="threshold-control">
      <label id={`${id}-iou`}>IoU <strong>{value.iou.toFixed(2)}</strong></label>
      <Slider className="threshold-slider" aria-labelledby={`${id}-iou`} value={[value.iou]} min={0.10} max={0.90} step={0.01}
        disabled={disabled} onValueChange={([iou]) => onChange({ ...value, iou })} />
    </div>
  </div>
}
