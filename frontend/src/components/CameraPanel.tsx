/** 浏览器媒体和 WebSocket 生命周期；每个会话只有一帧在途。 */
import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactElement } from "react";
import { detectImage, streamUrl } from "../api/client";
import type { DetectionOptions, DetectionResult } from "../types";
import { DetectionCanvas } from "./DetectionCanvas";
import { SummaryCards } from "./SummaryCards";

interface CameraPanelProps {
  options: DetectionOptions;
  onError: (message: string) => void;
}
interface StreamResultMessage extends DetectionResult {
  type: "result";
  frame_id: number;
}
interface StreamErrorMessage {
  type: "error";
  error?: { message?: string };
}

function isStreamResult(value: unknown): value is StreamResultMessage {
  if (typeof value !== "object" || value === null) return false;
  const item = value as Partial<StreamResultMessage>;
  return item.type === "result" && Number.isInteger(item.frame_id)
    && typeof item.width === "number" && typeof item.height === "number"
    && Array.isArray(item.detections) && typeof item.summary === "object";
}

function isStreamError(value: unknown): value is StreamErrorMessage {
  return typeof value === "object" && value !== null
    && (value as Partial<StreamErrorMessage>).type === "error";
}
interface CameraSession {
  mode: "photo" | "stream";
  options: DetectionOptions;
  media: MediaStream | null;
  socket: WebSocket | null;
  animation: number | null;
  timeout: number | null;
  pending: { id: number; blob: Blob; started: number } | null;
  photoBusy: boolean;
  controller: AbortController;
}
interface Snapshot { url: string; result: DetectionResult; started: number; session: CameraSession }
interface DisplayMetrics { elapsed: number; fps: number | null }
type CameraState = "idle" | "opening" | "photo" | "connecting" | "stream";

function releaseSession(session: CameraSession | null): void {
  if (!session) return;
  session.controller.abort();
  if (session.animation !== null) cancelAnimationFrame(session.animation);
  if (session.timeout !== null) window.clearTimeout(session.timeout);
  if (session.socket) {
    session.socket.onopen = null;
    session.socket.onclose = null;
    session.socket.onmessage = null;
    session.socket.onerror = null;
    session.socket.close();
  }
  session.media?.getTracks().forEach((track) => track.stop());
}

/** 只在用户主动操作后访问摄像头；离页、停止、超时都释放同一会话。 */
export function CameraPanel({ options, onError }: CameraPanelProps): ReactElement {
  const videoRef = useRef<HTMLVideoElement>(null);
  const sessionRef = useRef<CameraSession | null>(null);
  const snapshotUrlRef = useRef<string | null>(null);
  const frameCounterRef = useRef(0);
  const frameTimesRef = useRef<number[]>([]);
  const renderedUrlRef = useRef<string | null>(null);
  const [state, setState] = useState<CameraState>("idle");
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [photoBusy, setPhotoBusy] = useState(false);
  const [metrics, setMetrics] = useState<DisplayMetrics | null>(null);

  // 回调只随快照变化，指标更新不会导致画布反复绘制或重复计帧。
  const onRendered = useCallback((ready: boolean): void => {
    if (!ready || !snapshot || renderedUrlRef.current === snapshot.url) return;
    renderedUrlRef.current = snapshot.url;
    const now = performance.now();
    let fps: number | null = null;
    if (sessionRef.current === snapshot.session && snapshot.session.mode === "stream") {
      const times = frameTimesRef.current;
      times.push(now);
      // 至少保留两个样本，低于 1 FPS 时也能按真实帧间隔统计。
      while (times.length > 2 && times[0] < now - 1000) times.shift();
      if (times.length > 1 && now > times[0]) fps = (times.length - 1) * 1000 / (now - times[0]);
    }
    setMetrics({ elapsed: now - snapshot.started, fps });
  }, [snapshot]);

  useEffect(() => () => {
    releaseSession(sessionRef.current);
    sessionRef.current = null;
    if (snapshotUrlRef.current) URL.revokeObjectURL(snapshotUrlRef.current);
  }, []);

  function stop(): void {
    const session = sessionRef.current;
    sessionRef.current = null;
    releaseSession(session);
    if (videoRef.current) videoRef.current.srcObject = null;
    setState("idle");
    setPhotoBusy(false);
    frameTimesRef.current = [];
  }

  function publish(session: CameraSession, blob: Blob, result: DetectionResult, started: number): void {
    if (snapshotUrlRef.current) URL.revokeObjectURL(snapshotUrlRef.current);
    const url = URL.createObjectURL(blob);
    snapshotUrlRef.current = url;
    setSnapshot({ url, result, started, session });
  }

  async function capture(session: CameraSession): Promise<Blob | null> {
    const video = videoRef.current;
    if (!video || !video.videoWidth || sessionRef.current !== session) return null;
    // 采集分辨率有界，既减少上传流量，也确保帧与返回坐标使用同一尺寸。
    const ratio = Math.min(1, 1280 / video.videoWidth);
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * ratio);
    canvas.height = Math.round(video.videoHeight * ratio);
    const context = canvas.getContext("2d");
    if (!context) throw new Error("浏览器无法创建摄像头画布。");
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.82));
  }

  function fail(message: string): void {
    onError(message);
    stop();
  }

  async function sendFrame(session: CameraSession): Promise<void> {
    if (sessionRef.current !== session || session.pending) return;
    try {
      const started = performance.now();
      const blob = await capture(session);
      if (sessionRef.current !== session) return;
      if (!blob) {
        session.animation = requestAnimationFrame(() => void sendFrame(session));
        return;
      }
      if (session.socket?.readyState !== WebSocket.OPEN) return;
      const id = frameCounterRef.current++;
      session.pending = { id, blob, started };
      session.socket.send(JSON.stringify({ type: "frame", frame_id: id }));
      session.socket.send(blob);
      session.timeout = window.setTimeout(() => {
        if (sessionRef.current === session) fail("实时检测响应超时，摄像头已停止。");
      }, 30000);
    } catch (reason) {
      if (sessionRef.current === session) fail(reason instanceof Error ? reason.message : "实时采集失败。");
    }
  }

  async function start(mode: "photo" | "stream"): Promise<void> {
    if (sessionRef.current) return;
    onError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      onError("浏览器无法访问摄像头，请使用 localhost 或 HTTPS。");
      return;
    }
    const session: CameraSession = {
      mode, options: { ...options }, media: null, socket: null, animation: null,
      timeout: null, pending: null, photoBusy: false, controller: new AbortController(),
    };
    sessionRef.current = session;
    frameTimesRef.current = [];
    renderedUrlRef.current = null;
    setMetrics(null);
    setState("opening");
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (sessionRef.current !== session) {
        media.getTracks().forEach((track) => track.stop());
        return;
      }
      session.media = media;
      media.getVideoTracks().forEach((track) => {
        track.onended = () => {
          if (sessionRef.current === session) fail("摄像头已断开，采集已停止。");
        };
      });
      if (!videoRef.current) { stop(); return; }
      videoRef.current.srcObject = media;
      await videoRef.current.play();
      if (sessionRef.current !== session) return;
      if (mode === "photo") { setState("photo"); return; }
      setState("connecting");
      const socket = new WebSocket(streamUrl());
      session.socket = socket;
      session.timeout = window.setTimeout(() => {
        if (sessionRef.current === session) fail("实时检测连接超时，摄像头已停止。");
      }, 15000);
      socket.onopen = () => socket.send(JSON.stringify({ type: "configure", ...session.options }));
      socket.onmessage = (event: MessageEvent<string>) => {
        if (sessionRef.current !== session) return;
        try {
          const message = JSON.parse(event.data) as unknown;
          if (typeof message === "object" && message !== null && (message as { type?: string }).type === "configured") {
            if (session.timeout !== null) window.clearTimeout(session.timeout);
            setState("stream");
            void sendFrame(session);
          } else if (isStreamResult(message)) {
            const pending = session.pending;
            if (!pending || pending.id !== message.frame_id) {
              fail("实时检测帧号不匹配。");
              return;
            }
            if (session.timeout !== null) window.clearTimeout(session.timeout);
            // 只有结果返回后才同时展示该帧与检测框，上一帧不会画到新画面上。
            publish(session, pending.blob, message, pending.started);
            session.pending = null;
            session.animation = requestAnimationFrame(() => void sendFrame(session));
          } else if (isStreamError(message)) {
            fail(message.error?.message ?? "实时检测失败。");
          } else {
            fail("实时检测协议响应异常。");
          }
        } catch {
          fail("实时检测返回格式错误。");
        }
      };
      socket.onerror = () => { if (sessionRef.current === session) fail("实时检测连接失败，请检查后端。"); };
      socket.onclose = () => { if (sessionRef.current === session) fail("实时检测连接已断开，摄像头已释放。"); };
    } catch (reason) {
      if (sessionRef.current !== session) return;
      fail(reason instanceof DOMException && reason.name === "NotAllowedError"
        ? "浏览器未授予摄像头权限。" : "无法打开摄像头，请检查设备和浏览器权限。");
    }
  }

  async function takePhoto(): Promise<void> {
    const session = sessionRef.current;
    if (!session || session.mode !== "photo" || session.photoBusy) return;
    session.photoBusy = true;
    setPhotoBusy(true);
    onError("");
    const started = performance.now();
    try {
      const blob = await capture(session);
      if (!blob || sessionRef.current !== session) return;
      const result = await detectImage(
        new File([blob], "camera-photo.jpg", { type: "image/jpeg" }),
        session.options, session.controller.signal,
      );
      if (sessionRef.current === session) publish(session, blob, result, started);
    } catch (reason) {
      if (sessionRef.current === session) onError(reason instanceof Error ? reason.message : "拍照检测失败。");
    } finally {
      session.photoBusy = false;
      if (sessionRef.current === session) setPhotoBusy(false);
    }
  }

  const labels: Record<CameraState, string> = {
    idle: "未启动", opening: "正在请求摄像头权限", photo: "拍照模式",
    connecting: "正在连接检测服务", stream: "实时检测中",
  };
  return <div className="page-stack">
    <section className="toolbar panel"><div><h2>拍照与实时摄像头</h2>
      <p>开始时固定模型与阈值；修改参数后请停止并重新开始。</p></div>
      <span className="status-text" role="status">{labels[state]}</span></section>
    <section className="camera-layout">
      <div className="panel camera-preview">
        <div className="video-wrap"><video ref={videoRef} muted playsInline aria-label="浏览器摄像头预览" />
          {state === "idle" ? <div className="video-overlay">选择拍照或实时检测后请求摄像头权限</div> : null}</div>
        <div className="button-row">
          <button className="button primary" onClick={() => void start("photo")} disabled={state !== "idle"}>打开摄像头拍照</button>
          <button className="button primary" onClick={() => void takePhoto()} disabled={state !== "photo" || photoBusy}>{photoBusy ? "检测中…" : "拍照并检测"}</button>
          <button className="button primary" onClick={() => void start("stream")} disabled={state !== "idle"}>开始实时检测</button>
          <button className="button secondary" onClick={stop} disabled={state === "idle"}>停止并释放摄像头</button>
        </div>
      </div>
      <div className="panel camera-result"><div className="panel-heading"><h2>最近检测结果</h2><span>检测框对应采集帧</span></div>
        <DetectionCanvas imageUrl={snapshot?.url ?? null} result={snapshot?.result ?? null} alt="摄像头最近检测结果" onRendered={onRendered} />
        {metrics ? <p className="result-note">端到端 {metrics.elapsed.toFixed(0)} ms{state === "stream" ? metrics.fps === null ? " · 实际显示 FPS 统计中" : " · 实际显示 " + metrics.fps.toFixed(1) + " FPS" : ""}</p> : null}
      </div>
    </section>
    <SummaryCards result={snapshot?.result ?? null} />
  </div>;
}
