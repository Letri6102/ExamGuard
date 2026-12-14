/**
 * Xem lại bằng chứng của một cờ: phát chuỗi khung (đã làm mờ mặt trên máy thí sinh) như một đoạn video ngắn,
 * vẽ hộp YOLO (điện thoại, sách, tai nghe, người, màn hình phụ) và hộp khuôn mặt kèm nhãn + độ tin cậy.
 * Đây là khung ảnh rời quanh sự kiện, có cho mọi loại cờ. Video thật (không mờ mặt) phát ở `ClipPlayer.tsx`.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { api, apiBlob, errorText, fmtSec } from "../api";
import { whyLabel } from "./ClipPlayer";
import Icon from "./Icon";
import { Badge, Empty, Err } from "./ui";

type Detection = { group: string; label: string; conf: number; box: [number, number, number, number] };
export type EvidenceFrame = { name: string; t: number | null; why: string; faces: number[][]; detections: Detection[] };

export const GROUP_STYLE: Record<string, { label: string; color: string }> = {
  obj_phone: { label: "Điện thoại", color: "#ef4444" },
  obj_book: { label: "Sách / tài liệu", color: "#f59e0b" },
  obj_headphone: { label: "Tai nghe", color: "#a855f7" },
  obj_person_extra: { label: "Người", color: "#3b82f6" },
  obj_screen: { label: "Màn hình phụ", color: "#06b6d4" },
};
const FACE_COLOR = "#22c55e";
const SPEEDS = [0.5, 1, 2, 4];

/** Vẽ một khung + các hộp lên canvas, khớp độ rộng phần tử chứa và mật độ điểm ảnh của màn hình. */
function draw(canvas: HTMLCanvasElement, img: HTMLImageElement, f: EvidenceFrame, showObjects: boolean, showFaces: boolean) {
  const cssW = canvas.clientWidth;
  const cssH = Math.round(cssW * (img.naturalHeight / img.naturalWidth));
  const dpr = window.devicePixelRatio || 1;
  canvas.style.height = `${cssH}px`;
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(img, 0, 0, cssW, cssH);
  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textBaseline = "top";
  // nhãn trên mép trên của hộp (vật thể) hoặc dưới mép dưới (khuôn mặt) để hai loại nhãn không đè nhau
  const tag = (x: number, y: number, text: string, color: string, below = false) => {
    const w = ctx.measureText(text).width + 8;
    const ty = below ? Math.min(y, cssH - 18) : y - 18 >= 0 ? y - 18 : y;
    ctx.fillStyle = color;
    ctx.fillRect(x, ty, w, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 4, ty + 3);
  };
  if (showFaces) {
    ctx.setLineDash([5, 4]);
    for (const [x, y, w, h] of f.faces) {
      ctx.strokeStyle = FACE_COLOR;
      ctx.lineWidth = 2;
      ctx.strokeRect(x * cssW, y * cssH, w * cssW, h * cssH);
    }
    ctx.setLineDash([]);
    f.faces.forEach(([x, y, , h], i) => tag(x * cssW, (y + h) * cssH, f.faces.length > 1 ? `Khuôn mặt ${i + 1}` : "Khuôn mặt", FACE_COLOR, true));
  }
  if (showObjects) {
    for (const d of f.detections) {
      const st = GROUP_STYLE[d.group] || { label: d.label, color: "#64748b" };
      const [x1, y1, x2, y2] = d.box;
      ctx.strokeStyle = st.color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1 * cssW, y1 * cssH, (x2 - x1) * cssW, (y2 - y1) * cssH);
      tag(x1 * cssW, y1 * cssH, `${st.label} ${Math.round(d.conf * 100)}%`, st.color);
    }
  }
}

export default function EvidencePlayer({ flagId, startT }: { flagId: number; startT?: number }) {
  const [frames, setFrames] = useState<EvidenceFrame[] | null>(null);
  const [images, setImages] = useState<(HTMLImageElement | null)[]>([]);
  const [err, setErr] = useState("");
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [showObjects, setShowObjects] = useState(true);
  const [showFaces, setShowFaces] = useState(true);
  const canvas = useRef<HTMLCanvasElement>(null);
  const wrap = useRef<HTMLDivElement>(null);

  // tải danh sách khung + metadata, rồi tải ảnh (mỗi ảnh được server ghi nhật ký xem bằng chứng)
  useEffect(() => {
    let alive = true;
    const urls: string[] = [];
    api<EvidenceFrame[]>("staff", `/api/proctor/flags/${flagId}/evidence-meta`).then(async (list) => {
      if (!alive) return;
      setFrames(list);
      const imgs = await Promise.all(list.map(async (f) => {
        try {
          const url = URL.createObjectURL(await apiBlob(`/api/proctor/flags/${flagId}/evidence/${encodeURIComponent(f.name)}`));
          urls.push(url);
          const img = new Image();
          img.src = url;
          await img.decode();
          return img;
        } catch {
          return null; // đã hết hạn lưu hoặc lỗi mạng: bỏ khung đó
        }
      }));
      if (alive) setImages(imgs);
    }).catch((e) => alive && setErr(errorText(e)));
    return () => { alive = false; urls.forEach(URL.revokeObjectURL); };
  }, [flagId]);

  const n = frames?.length ?? 0;
  const frame = frames?.[i];
  const img = images[i];

  const render = useCallback(() => {
    if (canvas.current && img && frame) draw(canvas.current, img, frame, showObjects, showFaces);
  }, [img, frame, showObjects, showFaces]);
  useEffect(render, [render]);
  useEffect(() => {
    if (!wrap.current) return;
    const ro = new ResizeObserver(() => render());
    ro.observe(wrap.current);
    return () => ro.disconnect();
  }, [render]);

  // phát: chờ đúng khoảng cách thời gian thật giữa hai khung (kẹp 0,2–1,5 s), chia theo tốc độ
  useEffect(() => {
    if (!playing || !frames || !n) return;
    if (i >= n - 1) { setPlaying(false); return; }
    const gap = (frames[i + 1].t ?? 0) - (frames[i].t ?? 0);
    const ms = Math.min(1500, Math.max(200, (gap > 0 ? gap : 0.5) * 1000)) / speed;
    const id = window.setTimeout(() => setI((k) => Math.min(n - 1, k + 1)), ms);
    return () => clearTimeout(id);
  }, [playing, i, n, frames, speed]);

  const togglePlay = () => {
    if (!playing && i >= n - 1) setI(0);
    setPlaying(!playing);
  };
  const step = (d: number) => { setPlaying(false); setI((k) => Math.max(0, Math.min(n - 1, k + d))); };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  };

  if (err) return <Err msg={err} />;
  if (!frames) return <p className="muted">Đang tải bằng chứng…</p>;
  if (!n) return <Empty icon="camera" title="Không giữ khung bằng chứng cho cờ này" />;
  const t0 = frames[0].t ?? 0;
  const loaded = images.length > 0;
  // vị trí so với lúc bắt đầu cờ: âm = trước, dương = sau
  const rel = startT !== undefined && frame && frame.t !== null ? Math.round(frame.t - startT) : null;

  return (
    <div className="player" tabIndex={0} onKeyDown={onKey} aria-label="Trình xem bằng chứng">
      <div className="player-stage" ref={wrap}>
        {!loaded && <div className="player-loading">Đang tải {n} khung…</div>}
        {loaded && !img && <div className="player-loading">Khung này không còn (đã hết hạn lưu).</div>}
        <canvas ref={canvas} className="player-canvas" style={{ display: img ? "block" : "none" }} />
        {frame && (
          <div className="player-overlay">
            <span className="num">{frame.t !== null ? fmtSec(frame.t) : "–"}{rel !== null && ` (${rel > 0 ? "+" : rel < 0 ? "−" : ""}${Math.abs(rel)}s)`}</span>
            {frame.why && <span>{whyLabel(frame.why)}</span>}
          </div>
        )}
      </div>
      <div className="player-controls">
        <button className="ghost sm" onClick={() => step(-1)} disabled={i === 0} aria-label="Khung trước"><Icon name="arrowLeft" size={16} /></button>
        <button className="sm" onClick={togglePlay} disabled={!loaded} aria-label={playing ? "Tạm dừng" : "Phát"}>
          <Icon name={playing ? "pause" : "play"} size={15} />{playing ? "Dừng" : "Phát"}</button>
        <button className="ghost sm" onClick={() => step(1)} disabled={i >= n - 1} aria-label="Khung sau"><Icon name="arrowRight" size={16} /></button>
        <input type="range" min={0} max={n - 1} value={i} aria-label="Tua khung"
          onChange={(e) => { setPlaying(false); setI(Number(e.target.value)); }} />
        <span className="muted num">{i + 1}/{n}</span>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Tốc độ phát" className="player-speed">
          {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
        </select>
      </div>
      <div className="player-ticks" aria-hidden>
        {frames.map((f, k) => (
          <button key={f.name} className={`tick ${k === i ? "cur" : ""} ${f.detections.some((d) => d.group !== "obj_person_extra") || f.faces.length > 1 ? "hit" : ""}`}
            style={{ left: `${n > 1 ? (k / (n - 1)) * 100 : 0}%` }} onClick={() => { setPlaying(false); setI(k); }}
            title={`${fmtSec(f.t ?? t0)} · ${f.detections.length} hộp`} tabIndex={-1} />
        ))}
      </div>
      <div className="player-foot">
        <div className="cluster">
          <label className="check"><input type="checkbox" checked={showObjects} onChange={(e) => setShowObjects(e.target.checked)} />Hộp vật thể</label>
          <label className="check"><input type="checkbox" checked={showFaces} onChange={(e) => setShowFaces(e.target.checked)} />Hộp khuôn mặt</label>
        </div>
        <div className="cluster">
          {frame && frame.faces.length > 1 && <Badge tone="bad">{frame.faces.length} khuôn mặt</Badge>}
          {frame?.detections.map((d, k) => {
            const st = GROUP_STYLE[d.group] || { label: d.label, color: "#64748b" };
            return <span key={k} className="det-chip" style={{ borderColor: st.color }}><i style={{ background: st.color }} />{st.label} {Math.round(d.conf * 100)}%</span>;
          })}
          {frame && !frame.detections.length && <span className="muted">Không phát hiện vật thể trong khung này</span>}
        </div>
      </div>
      <p className="muted" style={{ margin: "8px 0 0" }}>Khuôn mặt đã được làm mờ ngay trên máy thí sinh. Phím ← → để chuyển khung, phím cách để phát/dừng.
        Mỗi lần xem ảnh bằng chứng đều được ghi nhật ký.</p>
    </div>
  );
}
