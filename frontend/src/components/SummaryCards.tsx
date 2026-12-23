import type { DetectionResult } from "../types";

interface SummaryCardsProps {
  result: DetectionResult | null;
}

export function SummaryCards({ result }: SummaryCardsProps) {
  const summary = result?.summary;
  const cards = [
    ["检测目标", summary?.total ?? 0, "neutral"],
    ["已佩戴口罩", summary?.compliant ?? 0, "success"],
    ["未佩戴口罩", summary?.non_compliant ?? 0, "danger"],
    ["佩戴不规范", summary?.incorrect ?? 0, "warning"],
    ["未知类别", summary?.unknown ?? 0, "info"],
  ] as const;
  return (
    <div className="summary-grid" aria-live="polite">
      {cards.map(([label, value, tone]) => (
        <div className={"summary-card " + tone} key={label}>
          <span>{label}</span>
          <strong>{value}</strong>
        </div>
      ))}
      {result ? (
        <div className="summary-meta">
          <span>设备：{result.device}</span>
          <span>推理：{result.inference_ms.toFixed(1)} ms</span>
          <span>服务：{result.service_ms.toFixed(1)} ms</span>
        </div>
      ) : null}
    </div>
  );
}
