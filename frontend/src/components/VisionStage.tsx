import type { ReactNode } from 'react'
import { Grid2x2, ScanLine, Tags } from 'lucide-react'
import type { InferenceClient, ModelInfo, Thresholds } from '@/lib/types'
import { ThresholdControls } from './ThresholdControls'

export interface VisionLayers {
  scan: boolean
  grid: boolean
  labels: boolean
}

export interface DetectionPageProps {
  model: ModelInfo | null
  ready: boolean
  client: InferenceClient | null
  thresholds: Thresholds
  onThresholds: (value: Thresholds) => void
  layers: VisionLayers
  onLayers: (value: VisionLayers) => void
}

const LAYERS = [
  { key: 'scan', label: '扫描光幕', icon: ScanLine },
  { key: 'grid', label: '取景网格', icon: Grid2x2 },
  { key: 'labels', label: '置信度标签', icon: Tags },
] as const

export function OpticalHud({ layers, scanning }: { layers: VisionLayers; scanning: boolean }) {
  return <div className="optical-hud" aria-hidden="true">
    <div className="optical-grid" data-visible={layers.grid} />
    <div className="optical-scan" data-visible={layers.scan && scanning} />
    <div className="optical-ticks" />
    <i /><i /><i /><i />
  </div>
}

type DockProps = Pick<DetectionPageProps, 'thresholds' | 'onThresholds' | 'layers' | 'onLayers'> & {
  children: ReactNode
  tools?: ReactNode
  disabled?: boolean
}

export function ControlDock({ thresholds, onThresholds, layers, onLayers, disabled, tools, children }: DockProps) {
  return <div className="dock-rail">
    <div className="control-dock" role="group" aria-label="取景控制">
      <ThresholdControls value={thresholds} onChange={onThresholds} disabled={disabled} />
      <div className="layer-controls" role="group" aria-label={tools ? '取景工具' : '取景图层'}>
        {LAYERS.map(({ key, label, icon: Icon }) => <button key={key} type="button" className="icon-button" title={label}
          aria-label={label} aria-pressed={layers[key]} onClick={() => onLayers({ ...layers, [key]: !layers[key] })}>
          <Icon size={17} strokeWidth={1.65} />
        </button>)}
        {tools}
      </div>
      <div className="dock-action">{children}</div>
    </div>
  </div>
}
