import { useEffect, useRef } from "react";
import type { DetectionResult, Detection } from "../types";

interface DetectionCanvasProps {
  imageUrl: string | null;
  result: DetectionResult | null;
  alt: string;
  onRendered?: (isRendered: boolean) => void;
}

const GROUP_COLORS: Record<Detection["group"], string> = {
  compliant: "#166534",
  non_compliant: "#991b1b",
  incorrect: "#92400e",
  unknown: "#1e40af",
};

export function DetectionCanvas({ imageUrl, result, alt, onRendered }: DetectionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const context = canvas.getContext("2d");
    if (!context) {
      return;
    }
    if (!imageUrl) {
      onRendered?.(false);
      context.clearRect(0, 0, canvas.width, canvas.height);
      canvas.width = 1;
      canvas.height = 1;
      return;
    }

    const image = new Image();
    let isActive = true;
    image.onload = () => {
      if (!isActive) return;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(image, 0, 0);
      if (!result) {
        return;
      }
      const scale = Math.max(1, Math.min(canvas.width, canvas.height) / 900);
      context.lineWidth = Math.max(2, 3 * scale);
      context.font = "600 " + Math.max(12, 16 * scale) + "px system-ui, sans-serif";
      result.detections.forEach((detection) => {
        const [x1, y1, x2, y2] = detection.bbox_xyxy;
        const scaleX = result.width > 0 ? canvas.width / result.width : 1;
        const scaleY = result.height > 0 ? canvas.height / result.height : 1;
        const left = x1 * scaleX;
        const top = y1 * scaleY;
        const width = (x2 - x1) * scaleX;
        const height = (y2 - y1) * scaleY;
        const color = GROUP_COLORS[detection.group];
        const caption = detection.label + " " + (detection.confidence * 100).toFixed(1) + "%";
        const textWidth = context.measureText(caption).width;
        const labelHeight = Math.max(22, 24 * scale);
        const labelTop = Math.max(0, top - labelHeight);
        context.strokeStyle = color;
        context.fillStyle = color;
        context.strokeRect(left, top, width, height);
        context.fillRect(left, labelTop, textWidth + 12 * scale, labelHeight);
        context.fillStyle = "#ffffff";
        context.fillText(caption, left + 6 * scale, labelTop + labelHeight - 6 * scale);
      });
      onRendered?.(true);
    };
    image.onerror = () => {
      if (!isActive) return;
      context.clearRect(0, 0, canvas.width, canvas.height);
      onRendered?.(false);
    };
    image.src = imageUrl;
    return () => {
      isActive = false;
      image.src = "";
    };
  }, [imageUrl, result, onRendered]);

  return (
    <div className="canvas-frame">
      {imageUrl ? (
        <canvas ref={canvasRef} role="img" aria-label={alt} />
      ) : (
        <div className="canvas-empty">选择图片后显示检测画面</div>
      )}
    </div>
  );
}
