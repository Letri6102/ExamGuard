/**
 * Phát clip bằng chứng (video + âm thanh, ~15 khung/giây) của một cờ: các đoạn WebM ~4 giây nối tiếp nhau trên một
 * dòng thời gian chung (thời gian phiên thi). Vẽ chồng hộp khuôn mặt (máy thí sinh dò ~1 lần/giây) và hộp YOLO
 * (lấy từ các khung ảnh bằng chứng cùng cờ, đúng thời điểm khung đó được phân tích).
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { api, apiBlob, errorText, fmtSec } from "../api";
import type { EvidenceFrame } from "./EvidencePlayer";
import { drawBoxes, WHY_VI } from "./evidenceDraw";
import Icon from "./Icon";
import { Empty, Err } from "./ui";

type ClipMeta = { name: string; t0: number; t1: number; why: string; clip_id: string; seq: number; audio: boolean;
  faces: [number, number[][]][] };
const SPEEDS = [0.5, 1, 1.5, 2];
const FACE_HOLD = 1.2;   // giây: hộp mặt dò ~1 lần/giây, giữ tới mẫu kế tiếp
const OBJ_HOLD = 0.5;    // giây: hộp YOLO chỉ có ở khung đã phân tích (~2 khung/giây khi có sự kiện)

export default function ClipPlayer({ flagId }: { flagId: number }) {
  const [clips, setClips] = useState<ClipMeta[] | null>(null);
  const [urls, setUrls] = useState<(string | null)[]>([]);
  const [frames, setFrames] = useState<EvidenceFrame[]>([]);
  const [err, setErr] = useState("");
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [muted, setMuted] = useState(false);
  const [showObjects, setShowObjects] = useState(true);
  const [showFaces, setShowFaces] = useState(true);
  const [now, setNow] = useState<number | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const seekTo = useRef<number | null>(null);

  // danh sách đoạn + hộp YOLO của các khung ảnh, rồi tải từng đoạn (mỗi lần tải được server ghi nhật ký xem bằng chứng)
  useEffect(() => {
    let alive = true;
    const made: string[] = [];
    (async () => {
      try {
        const list = await api<ClipMeta[]>("staff", `/api/proctor/flags/${flagId}/clips`);
        if (!alive) return;
        setClips(list);
        api<EvidenceFrame[]>("staff", `/api/proctor/flags/${flagId}/evidence-meta`).then((f) => alive && setFrames(f)).catch(() => {});
        const u = await Promise.all(list.map(async (c) => {
          try {
            const url = URL.createObjectURL(await apiBlob(`/api/proctor/flags/${flagId}/clips/${encodeURIComponent(c.name)}`));
            made.push(url);
            return url;
          } catch {
            return null;  // hết hạn lưu / lỗi mạng: bỏ đoạn đó
          }
        }));
        if (alive) setUrls(u);
      } catch (e) {
        if (alive) setErr(errorText(e));
      }
    })();
    return () => { alive = false; made.forEach(URL.revokeObjectURL); };
  }, [flagId]);

  const n = clips?.length ?? 0;
  const seg = clips?.[i];

  // đổi đoạn: nạp nguồn mới, tua tới vị trí đã chọn (nếu có), tiếp tục phát nếu đang phát
  useEffect(() => {
    const v = video.current;
    if (!v || !urls[i]) return;
    v.src = urls[i]!;
    v.playbackRate = speed;
    const onMeta = () => {
      if (seekTo.current !== null) { v.currentTime = Math.max(0, seekTo.current); seekTo.current = null; }
      if (playing) v.play().catch(() => setPlaying(false));
    };
    v.addEventListener("loadedmetadata", onMeta, { once: true });
    v.load();
    return () => v.removeEventListener("loadedmetadata", onMeta);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [i, urls]);

  useEffect(() => { if (video.current) video.current.playbackRate = speed; }, [speed]);
  useEffect(() => { if (video.current) video.current.muted = muted; }, [muted]);

  // vẽ hộp chồng lên video theo thời gian phiên hiện tại
  const paint = useCallback(() => {
    const v = video.current, c = canvas.current;
    if (!v || !c || !seg) return;
    const t = seg.t0 + (v.currentTime || 0);
    const cssW = v.clientWidth, cssH = v.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
      c.width = Math.round(cssW * dpr);
      c.height = Math.round(cssH * dpr);
      c.style.width = `${cssW}px`;
      c.style.height = `${cssH}px`;
    }
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    let face: number[][] = [];
    for (const [tf, boxes] of seg.faces) if (tf <= t + 0.2 && t - tf <= FACE_HOLD) face = boxes;
    const det = frames.filter((f) => f.t !== null && Math.abs(f.t - t) <= OBJ_HOLD).flatMap((f) => f.detections);
    drawBoxes(ctx, cssW, cssH, face, det, showObjects, showFaces);
    return t;
  }, [seg, frames, showObjects, showFaces]);

  useEffect(() => {
    let raf = 0, last = 0;
    const loop = (ts: number) => {
      const t = paint();
      if (t !== undefined && ts - last > 200) { setNow(t); last = ts; }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [paint]);

  const toggle = () => {
    const v = video.current;
    if (!v) return;
    if (playing) { v.pause(); setPlaying(false); return; }
    if (i >= n - 1 && v.ended) { setI(0); setPlaying(true); return; }
    v.play().then(() => setPlaying(true)).catch(() => setPlaying(false));
  };
  const goSeg = (k: number, offset = 0) => {
    if (k < 0 || k >= n) return;
    if (k === i && video.current) { video.current.currentTime = offset; return; }
    seekTo.current = offset;
    setI(k);
  };
  const seek = (t: number) => {
    if (!clips) return;
    const k = clips.findIndex((c) => t >= c.t0 && t < c.t1);
    const idx = k >= 0 ? k : clips.findIndex((c) => c.t0 >= t);
    if (idx >= 0) goSeg(idx, Math.max(0, t - clips[idx].t0));
  };

  if (err) return <Err msg={err} />;
  if (!clips) return <p className="muted">Đang tải clip…</p>;
  if (!n) return <Empty icon="camera" title="Cờ này không có clip" />;
  const T0 = clips[0].t0, T1 = clips[n - 1].t1;
  const loaded = urls.length > 0;
  const starts = clips.filter((c, k) => k === 0 || c.clip_id !== clips[k - 1].clip_id);

  return (
    <div className="player">
      <div className="player-stage clip-stage">
        {!loaded && <div className="player-loading">Đang tải {n} đoạn clip…</div>}
        {loaded && !urls[i] && <div className="player-loading">Đoạn này không còn (đã hết hạn lưu).</div>}
        <video ref={video} className="clip-video" playsInline preload="auto"
          onEnded={() => { if (i < n - 1) setI(i + 1); else setPlaying(false); }} />
        <canvas ref={canvas} className="clip-overlay" aria-hidden />
        {seg && (
          <div className="player-overlay">
            <span className="num">{fmtSec(now ?? seg.t0)}</span>
            {seg.why && <span>{WHY_VI[seg.why] || seg.why}</span>}
            {!seg.audio && <span>Không có tiếng</span>}
          </div>
        )}
      </div>
      <div className="player-controls">
        <button className="ghost sm" onClick={() => goSeg(i - 1)} disabled={i === 0} aria-label="Đoạn trước"><Icon name="arrowLeft" size={16} /></button>
        <button className="sm" onClick={toggle} disabled={!loaded} aria-label={playing ? "Tạm dừng" : "Phát"}>
          <Icon name={playing ? "pause" : "play"} size={15} />{playing ? "Dừng" : "Phát"}</button>
        <button className="ghost sm" onClick={() => goSeg(i + 1)} disabled={i >= n - 1} aria-label="Đoạn sau"><Icon name="arrowRight" size={16} /></button>
        <input type="range" min={T0} max={T1} step={0.1} value={now ?? T0} aria-label="Tua clip" onChange={(e) => seek(Number(e.target.value))} />
        <span className="muted num">{fmtSec(now ?? T0)} / {fmtSec(T1)}</span>
        <button className="ghost sm" onClick={() => setMuted(!muted)} aria-label={muted ? "Bật tiếng" : "Tắt tiếng"}>
          <Icon name={muted ? "x" : "mic"} size={15} />{muted ? "Đã tắt tiếng" : "Có tiếng"}</button>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Tốc độ phát" className="player-speed">
          {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
        </select>
      </div>
      <div className="player-ticks" aria-hidden>
        {starts.map((c) => (
          <button key={c.name} className="tick hit" style={{ left: `${T1 > T0 ? ((c.t0 - T0) / (T1 - T0)) * 100 : 0}%` }}
            onClick={() => seek(c.t0)} title={`${fmtSec(c.t0)} · ${WHY_VI[c.why] || c.why}`} tabIndex={-1} />
        ))}
      </div>
      <div className="player-foot">
        <div className="cluster">
          <label className="check"><input type="checkbox" checked={showObjects} onChange={(e) => setShowObjects(e.target.checked)} />Hộp vật thể</label>
          <label className="check"><input type="checkbox" checked={showFaces} onChange={(e) => setShowFaces(e.target.checked)} />Hộp khuôn mặt</label>
        </div>
        <span className="muted">Đoạn {i + 1}/{n} · {starts.length} lần ghi</span>
      </div>
      <p className="muted" style={{ margin: "8px 0 0" }}>Clip gồm khoảng 10 giây trước và 10 giây sau mỗi sự kiện, cắt từ bộ đệm trên máy thí sinh.
        Hình và tiếng là dữ liệu cá nhân của thí sinh: chỉ dùng để xác nhận hành vi. Mỗi lần xem đều được ghi nhật ký.</p>
    </div>
  );
}
