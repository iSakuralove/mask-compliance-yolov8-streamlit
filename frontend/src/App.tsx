import { useEffect, useRef, useState } from "react";
import { ApiClientError, assetUrl, cancelVideo, createVideo, detectImage, fetchEvaluation, fetchExampleFile, fetchExamples, fetchModels, fetchVideo } from "./api/client";
import { CameraPanel } from "./components/CameraPanel";
import { DetectionCanvas } from "./components/DetectionCanvas";
import { SummaryCards } from "./components/SummaryCards";
import type { DetectionOptions, DetectionResult, EvaluationResponse, ExampleInfo, ModelInfo, VideoJob } from "./types";

type Page = "image" | "camera" | "video" | "evaluation";

const VIDEO_STATUS_LABELS: Record<VideoJob["status"], string> = {
  queued: "排队中",
  running: "处理中",
  succeeded: "已完成",
  failed: "失败",
  cancelled: "已取消",
};
const VIDEO_TERMINAL_STATUSES = new Set(["succeeded", "failed", "cancelled"]);

function isMissingVideo(error: unknown): boolean {
  return error instanceof ApiClientError && error.status === 404;
}

function errorMessage(error: unknown): string {
  if (error instanceof ApiClientError) {
    return error.message + (error.requestId ? "（请求 ID：" + error.requestId + "）" : "");
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "操作失败，请稍后重试。";
}

function DetectionTable({ result }: { result: DetectionResult | null }) {
  if (!result || result.detections.length === 0) {
    return <div className="empty-state">当前阈值下没有检测到目标。</div>;
  }
  return (
    <div className="table-scroll">
      <table>
        <thead><tr><th>序号</th><th>识别结果</th><th>原始类别</th><th>置信度</th><th>边界框</th></tr></thead>
        <tbody>
          {result.detections.map((detection, index) => (
            <tr key={detection.class_id + "-" + index}>
              <td>{index + 1}</td>
              <td><span className={"tag " + detection.group}>{detection.label}</span></td>
              <td>{detection.raw_label}</td>
              <td>{(detection.confidence * 100).toFixed(1)}%</td>
              <td>({detection.bbox_xyxy.map((value) => Math.round(value)).join(", ")})</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ControlPanel({
  models,
  options,
  onChange,
}: {
  models: ModelInfo[];
  options: DetectionOptions;
  onChange: (next: DetectionOptions) => void;
}) {
  const selected = models.find((model) => model.id === options.model_id);
  return (
    <aside className="control-panel">
      <div className="brand-block"><span className="brand-icon">😷</span><div><strong>口罩合规</strong><small>视觉巡检系统</small></div></div>
      <div className="control-section">
        <label htmlFor="model-select">推理模型</label>
        <select id="model-select" value={options.model_id} onChange={(event) => onChange({ ...options, model_id: event.target.value })}>
          {models.map((model) => <option value={model.id} key={model.id} disabled={!model.available}>{model.name}</option>)}
        </select>
        <p className="help-text">{selected?.description ?? "正在加载模型列表…"}</p>
      </div>
      <div className="control-section">
        <label htmlFor="confidence-range">置信度阈值 <strong>{options.confidence.toFixed(2)}</strong></label>
        <input id="confidence-range" type="range" min="0.1" max="0.95" step="0.05" value={options.confidence} onChange={(event) => onChange({ ...options, confidence: Number(event.target.value) })} />
      </div>
      <div className="control-section">
        <label htmlFor="iou-range">IoU 阈值 <strong>{options.iou.toFixed(2)}</strong></label>
        <input id="iou-range" type="range" min="0.1" max="0.9" step="0.05" value={options.iou} onChange={(event) => onChange({ ...options, iou: Number(event.target.value) })} />
      </div>
      <div className="control-note"><strong>当前策略</strong><span>图片：下次检测应用新参数</span><span>视频 / 实时：调整后需重新启动</span><span>未知类别单独计数</span><span>图片处理后不保存</span></div>
    </aside>
  );
}

function ImagePage({
  examples,
  options,
  onError,
}: {
  examples: ExampleInfo[];
  options: DetectionOptions;
  onError: (message: string) => void;
}) {
  const [file, setFile] = useState<File | null>(null);
  const [sourceUrl, setSourceUrl] = useState<string | null>(null);
  const [sourceName, setSourceName] = useState("尚未选择图片");
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [resultReady, setResultReady] = useState(false);
  const [busy, setBusy] = useState<"loading" | "detecting" | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const requestRef = useRef<AbortController | null>(null);

  useEffect(() => () => {
    requestRef.current?.abort();
    requestRef.current = null;
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
    }
  }, []);

  const useFile = (nextFile: File) => {
    // 换图使旧请求失效，避免延迟结果绘制到新的输入图像。
    requestRef.current?.abort();
    requestRef.current = null;
    setBusy(null);
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
    }
    objectUrlRef.current = URL.createObjectURL(nextFile);
    setSourceUrl(objectUrlRef.current);
    setFile(nextFile);
    setSourceName(nextFile.name);
    setResult(null);
    setResultReady(false);
  };

  const chooseExample = async (example: ExampleInfo) => {
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    setBusy("loading");
    setResult(null);
    setResultReady(false);
    try {
      onError("");
      const nextFile = await fetchExampleFile(example, controller.signal);
      if (requestRef.current === controller) useFile(nextFile);
    } catch (error) {
      if (requestRef.current === controller) onError(errorMessage(error));
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        setBusy(null);
      }
    }
  };

  const runDetection = async () => {
    if (!file) {
      onError("请先选择或上传图片。");
      return;
    }
    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    try {
      setBusy("detecting");
      onError("");
      setResultReady(false);
      const nextResult = await detectImage(file, options, controller.signal);
      if (requestRef.current === controller) setResult(nextResult);
    } catch (error) {
      if (requestRef.current === controller) onError(errorMessage(error));
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;
        setBusy(null);
      }
    }
  };

  const download = () => {
    const canvas = document.querySelector<HTMLCanvasElement>(".image-result .canvas-frame canvas");
    if (!canvas) {
      onError("当前没有可下载的检测结果。");
      return;
    }
    canvas.toBlob((blob) => {
      if (!blob) {
        onError("无法生成结果图片。");
        return;
      }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "mask-detection-result.png";
      link.click();
      URL.revokeObjectURL(link.href);
    }, "image/png");
  };

  return (
    <div className="page-stack">
      <section className="toolbar panel">
        <div><h2>图片检测</h2><p>上传图片或使用内置示例，检测结果在浏览器画布中绘制。</p></div>
        <div className="button-row"><button className="button primary" onClick={() => void runDetection()} disabled={Boolean(busy) || !file}>{busy === "loading" ? "正在加载…" : busy === "detecting" ? "检测中…" : "开始检测"}</button><button className="button secondary" onClick={download} disabled={!result || !resultReady}>下载结果图</button></div>
      </section>
      <section className="panel source-panel">
        <div className="panel-heading"><h2>选择输入</h2><span>{sourceName}</span></div>
        <div className="source-grid">
          <label className="upload-box"><input type="file" accept="image/jpeg,image/png" onChange={(event) => { const next = event.currentTarget.files?.[0]; if (next) useFile(next); }} /><span>选择 JPG / PNG 图片</span><small>服务端会再次校验格式、大小和真实内容</small></label>
          <div className="example-box"><label htmlFor="example-select">内置测试示例</label><select id="example-select" defaultValue="" onChange={(event) => { const example = examples.find((item) => item.id === event.target.value); if (example) void chooseExample(example); }}><option value="" disabled>选择一张示例图</option>{examples.map((example) => <option value={example.id} key={example.id}>{example.name}</option>)}</select></div>
        </div>
      </section>
      <section className="image-columns">
        <div className="panel"><div className="panel-heading"><h2>原始图像</h2><span>{sourceName}</span></div><DetectionCanvas imageUrl={sourceUrl} result={null} alt="原始输入图像" /></div>
        <div className="panel image-result"><div className="panel-heading"><h2>检测结果</h2><span>{result ? result.device : "等待检测"}</span></div><DetectionCanvas imageUrl={sourceUrl} result={result} alt="带检测框的结果图" onRendered={setResultReady} /></div>
      </section>
      <SummaryCards result={result} />
      <section className="panel"><div className="panel-heading"><h2>检测明细</h2><span>{result ? result.detections.length + " 个目标" : "暂无结果"}</span></div><DetectionTable result={result} /></section>
    </div>
  );
}

function VideoPage({ options, onError }: { options: DetectionOptions; onError: (message: string) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [job, setJob] = useState<VideoJob | null>(null);
  const [busy, setBusy] = useState(false);
  const jobRef = useRef<VideoJob | null>(null);
  const mountedRef = useRef(false);
  const jobId = job?.id;
  const jobStatus = job?.status;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      const activeJob = jobRef.current;
      if (activeJob && !VIDEO_TERMINAL_STATUSES.has(activeJob.status)) {
        void cancelVideo(activeJob.id).catch(() => undefined);
      }
    };
  }, []);

  useEffect(() => {
    if (!jobId || !jobStatus || VIDEO_TERMINAL_STATUSES.has(jobStatus)) {
      return;
    }
    let active = true;
    let pollFailed = false;
    let timer: number;
    const controller = new AbortController();
    const poll = async (): Promise<void> => {
      try {
        const next = await fetchVideo(jobId, controller.signal);
        if (!active || jobRef.current?.id !== jobId) return;
        if (pollFailed) { onError(""); pollFailed = false; }
        jobRef.current = next;
        setJob(next);
        if (VIDEO_TERMINAL_STATUSES.has(next.status)) return;
      } catch (error) {
        if (!active || jobRef.current?.id !== jobId) return;
        pollFailed = true;
        if (isMissingVideo(error)) {
          jobRef.current = null;
          setJob(null);
        }
        onError(errorMessage(error));
        if (isMissingVideo(error)) return;
      }
      // 一次请求失败后也继续调度；换任务或离页时中止在途查询。
      timer = window.setTimeout(() => void poll(), 900);
    };
    timer = window.setTimeout(() => void poll(), 900);
    return () => { active = false; window.clearTimeout(timer); controller.abort(); };
  }, [jobId, jobStatus, onError]);

  const submit = async () => {
    if (!file) {
      onError("请先选择视频文件。");
      return;
    }
    try {
      setBusy(true);
      onError("");
      const next = await createVideo(file, options);
      if (!mountedRef.current) {
        // 保留上传响应以取得任务 ID，离页后的迟到任务也必须取消。
        await cancelVideo(next.id);
        return;
      }
      jobRef.current = next;
      setJob(next);
    } catch (error) {
      if (mountedRef.current) onError(errorMessage(error));
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  const cancel = async () => {
    const current = jobRef.current;
    if (!current) return;
    try {
      const next = await cancelVideo(current.id);
      if (mountedRef.current && jobRef.current?.id === current.id) {
        jobRef.current = next;
        setJob(next);
      }
    } catch (error) {
      if (mountedRef.current && jobRef.current?.id === current.id) {
        if (isMissingVideo(error)) {
          jobRef.current = null;
          setJob(null);
        }
        onError(errorMessage(error));
      }
    }
  };

  const selectFile = async (next: File | undefined) => {
    if (!next) return;
    const previous = jobRef.current;
    setBusy(true);
    try {
      if (previous && !VIDEO_TERMINAL_STATUSES.has(previous.status)) {
        try {
          await cancelVideo(previous.id);
        } catch (error) {
          if (!isMissingVideo(error)) throw error;
        }
      }
      if (!mountedRef.current) return;
      jobRef.current = null;
      setJob(null);
      setFile(next);
      onError("");
    } catch (error) {
      if (mountedRef.current) onError(errorMessage(error));
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  };

  const previewUrl = job?.preview_base64 ? "data:image/jpeg;base64," + job.preview_base64 : null;
  const progress = job && job.total_frames > 0 ? Math.min(100, (job.frames_processed / job.total_frames) * 100) : 0;
  return (
    <div className="page-stack">
      <section className="toolbar panel"><div><h2>视频检测</h2><p>服务端按帧处理视频，支持进度查询和取消；统计按当前帧目标数展示。</p></div><div className="button-row"><button className="button primary" onClick={() => void submit()} disabled={busy || !file || Boolean(job && !VIDEO_TERMINAL_STATUSES.has(job.status))}>{busy ? "提交中…" : "开始处理"}</button><button className="button secondary" onClick={() => void cancel()} disabled={!job || VIDEO_TERMINAL_STATUSES.has(job.status)}>取消任务</button></div></section>
      <section className="panel source-panel"><div className="panel-heading"><h2>视频文件</h2><span>{file?.name ?? "未选择"}</span></div><label className="upload-box"><input type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-m4v" disabled={busy} onChange={(event) => { void selectFile(event.currentTarget.files?.[0]); }} /><span>选择 MP4 / MOV / AVI / M4V</span><small>服务端限制 100 MiB、120 秒、3600 帧和 1920×1080 像素总量</small></label></section>
      {job ? <section className="video-layout"><div className="panel"><div className="panel-heading"><h2>处理预览</h2><span className={"status-pill " + job.status}>{VIDEO_STATUS_LABELS[job.status]}</span></div><DetectionCanvas imageUrl={previewUrl} result={job.latest} alt="视频最近处理帧" /></div><div className="panel video-status"><h2>任务状态</h2><div className="progress-track"><span style={{ width: progress + "%" }} /></div><strong>{job.frames_processed} / {job.total_frames || "?"} 帧</strong><p>任务 ID：{job.id}</p><p>模型：{job.model_id}</p><p>输入帧率：{job.fps ? job.fps.toFixed(1) : "-"} FPS</p>{job.error ? <div className="alert error">{job.error.message}</div> : null}</div></section> : <div className="empty-state panel">选择视频后开始处理。</div>}
      <SummaryCards result={job?.latest ?? null} />
    </div>
  );
}

function EvaluationPage({ evaluation, onLoad, onError }: { evaluation: EvaluationResponse | null; onLoad: () => void; onError: (message: string) => void }) {
  const requestedRef = useRef(false);
  useEffect(() => {
    if (!evaluation && !requestedRef.current) {
      requestedRef.current = true;
      void onLoad();
    }
  }, [evaluation, onLoad]);
  return <div className="page-stack"><section className="toolbar panel"><div><h2>模型训练与部署评估</h2><p>{evaluation?.source ?? "正在加载历史评测记录…"}</p></div></section>{evaluation ? <><section className="panel table-panel"><div className="panel-heading"><h2>跨数据集量化对比</h2><span>历史记录</span></div><div className="table-scroll"><table><thead><tr><th>模型</th><th>推理引擎</th><th>街拍验证集</th><th>独立人像集</th><th>单帧耗时</th></tr></thead><tbody>{evaluation.rows.map((row) => <tr key={row.model}><td>{row.model}</td><td>{row.engine}</td><td>{row.kaggle_map50}</td><td>{row.naj_map50}</td><td>{row.inference_ms}</td></tr>)}</tbody></table></div></section><section className="panel table-panel"><div className="panel-heading"><h2>自训模型各类别精细指标</h2><span>历史验证记录</span></div><div className="table-scroll"><table><thead><tr><th>类别</th><th>验证框数</th><th>Precision</th><th>Recall</th><th>mAP@0.5</th><th>mAP@0.5:0.95</th></tr></thead><tbody>{evaluation.per_class.map((row) => <tr key={row.category}><td>{row.category}</td><td>{row.boxes}</td><td>{row.precision}</td><td>{row.recall}</td><td>{row.map50}</td><td>{row.map50_95}</td></tr>)}</tbody></table></div></section><section className="asset-grid">{evaluation.assets.map((asset) => <figure className="panel" key={asset.id}><img src={assetUrl(asset.url)} alt={asset.name} /><figcaption>{asset.name}</figcaption></figure>)}</section></> : <div className="empty-state panel">评测记录加载失败或暂不可用。<button className="button secondary" onClick={() => { onError(""); void onLoad(); }}>重新加载</button></div>}</div>;
}

export function App() {
  const [page, setPage] = useState<Page>("image");
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [examples, setExamples] = useState<ExampleInfo[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationResponse | null>(null);
  const [options, setOptions] = useState<DetectionOptions>({ model_id: "unified-pt", confidence: 0.4, iou: 0.45 });
  const [error, setError] = useState("");
  const selectedModel = models.find((model) => model.id === options.model_id);

  useEffect(() => {
    let active = true;
    Promise.all([fetchModels(), fetchExamples()]).then(([nextModels, nextExamples]) => {
      if (!active) return;
      setModels(nextModels);
      setExamples(nextExamples);
      const firstAvailable = nextModels.find((model) => model.available);
      if (firstAvailable) setOptions((current) => ({ ...current, model_id: firstAvailable.id }));
    }).catch((reason: unknown) => { if (active) setError(errorMessage(reason)); });
    return () => { active = false; };
  }, []);

  const loadEvaluation = async () => {
    try { setError(""); setEvaluation(await fetchEvaluation()); } catch (reason) { setError(errorMessage(reason)); }
  };

  const renderPage = () => {
    if (page === "image") return <ImagePage examples={examples} options={options} onError={setError} />;
    if (page === "camera") return <CameraPanel options={options} onError={setError} />;
    if (page === "video") return <VideoPage options={options} onError={setError} />;
    return <EvaluationPage evaluation={evaluation} onLoad={loadEvaluation} onError={setError} />;
  };

  const navItems: [Page, string][] = [["image", "图片检测"], ["camera", "拍照 / 实时摄像头"], ["video", "视频检测"], ["evaluation", "模型评测"]];
  return <div className="app-shell"><ControlPanel models={models} options={options} onChange={setOptions} /><main className="main-content"><header className="topbar"><div><p className="eyebrow">YOLOv8 · 浏览器前端 + Python 推理服务</p><h1>口罩佩戴合规检测</h1></div><div className="device-badge"><span className={selectedModel?.device.startsWith("cuda") ? "dot online" : "dot"} />{selectedModel?.device ?? "后端连接中"}</div></header><nav className="page-nav" aria-label="功能导航">{navItems.map(([key, label]) => <button className={page === key ? "nav-button active" : "nav-button"} key={key} onClick={() => { setPage(key); setError(""); }}>{label}</button>)}</nav>{error ? <div className="alert error" role="alert">{error}<button aria-label="关闭提示" onClick={() => setError("")}>×</button></div> : null}{renderPage()}</main></div>;
}
