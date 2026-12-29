/**
 * Trang thử camera (/test/camera): bật camera, xem ngay mô hình thấy gì, đo fps và tỉ lệ phát hiện từng tình huống.
 * Chỉ dùng được khi server bật DEV_QUICK_LOGIN. Dùng lại đúng mã của giờ thi (FaceTracker, blurredFrame, keystrokeWindow)
 * và đúng mô hình + luật ở server, nhưng không tạo phiên thi và không lưu gì.
 */
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import schema from "../../../../shared/feature_schema.json";
import { api, errorText } from "../../api";
import { GROUP_STYLE } from "../../components/EvidencePlayer";
import Icon from "../../components/Icon";
import { Alert, Badge, Card, Empty, Err, RiskBar, StatCard } from "../../components/ui";
import { blurredFrame, FaceTracker, pose, type Face } from "../../monitor/face";
import {
  faceWindow, keystrokeWindow, keyTimings, median, PRIVATE_KEYSTROKE_FEATURES, privatize,
  type FaceSample, type KeyBaseline, type KeyEvent,
} from "../../monitor/features";
import { CLEAN, LOW_CONF, ratePerSecond, RULE_CONF, SIGNALS, summarize, type Row, type Signals } from "./measure";

type Box = { group: string; label: string; conf: number; box: number[] };
type Detect = { groups: Record<string, number>; boxes: Box[]; ms: number };
type Info = { yolo: boolean; dynamic_size: boolean; frame_width: 320 | 480; classes: string[]; scorer: string; scorer_validated: boolean; flag_threshold: number };
type Reason = { code: string; label: string; weight: number };
type Config = { mode: "fast" | "exam"; imgsz: 320 | 480 | 640; blur: boolean; conf: number };
type SavedRow = Row & { id: number; cfg: string };
type Perf = { yoloFps: number; serverMs: number; roundMs: number; faceFps: number; faceMs: number; camFps: number; size: string };

const PREP_S = 3;
const RECORD_S = 10;
const WINDOW_MS = schema.window_seconds * 1000;
const FACE_FAST_MS = 66;
const MIN_WARM_KEYS = 30;
const PERF0: Perf = { yoloFps: 0, serverMs: 0, roundMs: 0, faceFps: 0, faceMs: 0, camFps: 0, size: "" };
const pct = (x: number) => `${Math.round(x * 100)}%`;
const labelOf = (key: string) => SIGNALS.find((s) => s.key === key)?.label ?? "Ngồi bình thường (đo báo nhầm)";
const push = (a: number[], x: number, max = 120) => { a.push(x); if (a.length > max) a.shift(); };

export default function CameraTest() {
  const video = useRef<HTMLVideoElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const [info, setInfo] = useState<Info | null>(null);
  const [err, setErr] = useState("");
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [cfg, setCfg] = useState<Config>({ mode: "fast", imgsz: 320, blur: true, conf: LOW_CONF });
  const [signals, setSignals] = useState<Signals>({});
  const [peaks, setPeaks] = useState<Signals>({});
  const [perf, setPerf] = useState<Perf>(PERF0);
  const [rules, setRules] = useState<{ score: number; reasons: Reason[] }>({ score: 0, reasons: [] });
  const [keys, setKeys] = useState<Record<string, number>>({});
  const [keyInfo, setKeyInfo] = useState({ total: 0, ime: 0, warm: 0 });
  const [target, setTarget] = useState("obj_phone");
  const [phase, setPhase] = useState<{ kind: "prep" | "rec"; left: number } | null>(null);
  const [rows, setRows] = useState<SavedRow[]>([]);

  // Vòng lặp đọc cấu hình qua ref để đổi nút là áp dụng ngay, không phải bật lại camera
  const cfgRef = useRef(cfg);
  cfgRef.current = cfg;
  const recording = useRef<Signals[] | null>(null);
  const keyEvents = useRef<KeyEvent[]>([]);
  const typed = useRef({ chars: 0, compositions: 0 });
  const recTimer = useRef(0);

  useEffect(() => {
    api<Info>(null, "/api/dev/info").then((i) => {
      setInfo(i);
      setCfg((c) => ({ ...c, imgsz: i.frame_width }));   // mặc định đúng cỡ giờ thi
    }).catch((e) => setErr(e.status === 404
      ? "Trang này chỉ mở khi server chạy với DEV_QUICK_LOGIN=1." : errorText(e)));
    return () => window.clearInterval(recTimer.current);
  }, []);

  useEffect(() => {
    if (!running) return;
    const v = video.current!;
    const abort = new AbortController();
    const timers = new Set<number>();
    const later = (fn: () => void, ms: number) => {
      const id = window.setTimeout(() => { timers.delete(id); if (!abort.signal.aborted) fn(); }, ms);
      timers.add(id);
    };
    const tracker = new FaceTracker();
    let stream: MediaStream | null = null;
    let faces: Face[] = [];
    let boxes: Box[] = [];
    let groups: Record<string, number> = {};
    let samples: FaceSample[] = [];
    let baseline: KeyBaseline | null = null;
    const warm = { dwell: [] as number[], flight: [] as number[] };
    const stamps = { yolo: [] as number[], face: [] as number[], cam: [] as number[] };
    const ms = { server: [] as number[], round: [] as number[], face: [] as number[] };

    const now = () => performance.now();
    const current = (): Signals => {
      const p = faces[0] ? pose(faces[0]) : null;
      return { ...groups, multi_face: faces.length >= 2 ? 1 : 0, no_face: faces.length ? 0 : 1,
        head_away: p && (Math.abs(p.yaw) > 30 || Math.abs(p.pitch) > 25) ? 1 : 0 };
    };
    const draw = () => {
      if (overlay.current) drawBoxes(overlay.current, v, faces, boxes);
    };

    const loopFace = () => {
      faces = tracker.detect(v);
      push(stamps.face, now());
      push(ms.face, tracker.lastMs, 30);
      const f = faces[0];
      const p = f ? pose(f) : { yaw: 0, pitch: 0 };
      samples.push({ t: now() / 1000, count: faces.length, yaw: p.yaw, pitch: p.pitch, cx: f ? f.x + f.w / 2 : 0,
        cy: f ? f.y + f.h / 2 : 0, size: f ? f.w * f.h : 0, conf: f?.score ?? 0 });
      draw();
      later(loopFace, cfgRef.current.mode === "fast" ? FACE_FAST_MS : 1000);
    };

    const loopYolo = async () => {
      const c = cfgRef.current;
      const t0 = now();
      let wait = 0;
      try {
        const blob = await blurredFrame(v, c.blur ? faces : [], c.imgsz);
        if (blob) {
          const r = await api<Detect>(null, `/api/dev/detect?conf=${c.conf}&imgsz=${c.imgsz}`,
            { method: "POST", body: blob, headers: { "Content-Type": "image/jpeg" }, signal: abort.signal });
          if (abort.signal.aborted) return;
          groups = r.groups;
          boxes = r.boxes;
          push(stamps.yolo, now());
          push(ms.server, r.ms, 30);
          push(ms.round, now() - t0, 30);
          const s = current();
          recording.current?.push(s);
          setSignals(s);
          setPeaks((old) => Object.fromEntries(SIGNALS.map(({ key }) => [key, Math.max(old[key] ?? 0, s[key] ?? 0)])));
          setErr("");
          draw();
        }
      } catch (e) {
        if (abort.signal.aborted) return;
        setErr(errorText(e));
        wait = 2000;
      }
      later(loopYolo, cfgRef.current.mode === "exam" ? 1500 + Math.random() * 1000 : wait);
    };

    // Cửa sổ 2 giây như giờ thi: đặc trưng mặt + vật thể + nhịp gõ -> bộ luật thật ở server
    const loopWindow = async () => {
      const ev = keyEvents.current;
      keyEvents.current = [];
      const { chars, compositions } = typed.current;
      typed.current = { chars: 0, compositions: 0 };
      if (!baseline) {
        const k = keyTimings(ev);
        warm.dwell.push(...k.dwell);
        warm.flight.push(...k.flight.filter((f) => f < 5000));
        if (warm.dwell.length >= MIN_WARM_KEYS && warm.flight.length >= MIN_WARM_KEYS) {
          baseline = { dwell: median(warm.dwell), flight: median(warm.flight) };
        }
      }
      const ks = privatize(keystrokeWindow(ev, compositions, chars, WINDOW_MS / 1000, baseline), PRIVATE_KEYSTROKE_FEATURES,
        schema.privacy.keystroke_laplace_epsilon, schema.privacy.keystroke_quantize);
      const down = ev.filter((e) => e.type === "down");
      if (down.length) {
        setKeys(ks);
        setKeyInfo((o) => ({ total: o.total + down.length, ime: o.ime + down.filter((e) => e.ime).length, warm: warm.dwell.length }));
      }
      const fw = faceWindow(samples);
      const hasFace = samples.length > 0;
      samples = [];
      setPerf({ yoloFps: ratePerSecond(stamps.yolo, now()), serverMs: median(ms.server), roundMs: median(ms.round),
        faceFps: ratePerSecond(stamps.face, now()), faceMs: median(ms.face), camFps: ratePerSecond(stamps.cam, now()),
        size: `${v.videoWidth}×${v.videoHeight}` });
      try {
        const r = await api(null, "/api/dev/score", { method: "POST", signal: abort.signal, json: {
          values: { ...fw, ...groups, ...ks }, masks: { face: hasFace ? 1 : 0, object: stamps.yolo.length ? 1 : 0, keystroke: 1 } } });
        if (!abort.signal.aborted) setRules(r);
      } catch { /* lỗi mạng đã hiện ở vòng YOLO */ }
      later(loopWindow, WINDOW_MS);
    };

    const countFrame = () => {
      if (abort.signal.aborted) return;
      push(stamps.cam, now());
      v.requestVideoFrameCallback?.(countFrame);
    };

    (async () => {
      try {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("Trình duyệt không hỗ trợ camera (cần HTTPS hoặc localhost).");
        const [s] = await Promise.all([
          navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" } }),
          tracker.init(),
        ]);
        stream = s;
        if (abort.signal.aborted) { s.getTracks().forEach((t) => t.stop()); tracker.close(); return; }
        v.srcObject = s;
        await v.play();
        if (abort.signal.aborted) return;
        setStarting(false);
        countFrame();
        loopFace();
        if (info?.yolo) loopYolo();
        later(loopWindow, WINDOW_MS);
      } catch (e) {
        if (abort.signal.aborted) return;
        setErr(e instanceof DOMException && e.name === "NotAllowedError"
          ? "Trình duyệt chưa cho phép camera. Bấm biểu tượng camera trên thanh địa chỉ để cho phép, rồi bật lại."
          : e instanceof DOMException && e.name === "NotFoundError" ? "Không tìm thấy camera nào trên máy này." : errorText(e));
        setRunning(false);
        setStarting(false);
      }
    })();

    return () => {
      abort.abort();
      timers.forEach((t) => window.clearTimeout(t));
      stream?.getTracks().forEach((t) => t.stop());
      v.srcObject = null;
      tracker.close();
      window.clearInterval(recTimer.current);
      recording.current = null;
      setPhase(null);
      const c = overlay.current;
      c?.getContext("2d")?.clearRect(0, 0, c.width, c.height);
    };
  }, [running, info]);

  const start = () => {
    setErr("");
    setSignals({});
    setPeaks({});
    setPerf(PERF0);
    setKeyInfo({ total: 0, ime: 0, warm: 0 });
    setKeys({});
    setStarting(true);
    setRunning(true);
  };

  const record = () => {
    setCfg((c) => ({ ...c, mode: "fast" })); // đo cần nhiều khung; chế độ như giờ thi chỉ có 1–2 khung trong 10 giây
    const t0 = performance.now();
    const { imgsz, blur } = cfgRef.current;
    const tick = () => {
      const s = (performance.now() - t0) / 1000;
      if (s < PREP_S) { setPhase({ kind: "prep", left: Math.ceil(PREP_S - s) }); return; }
      if (s < PREP_S + RECORD_S) {
        recording.current ??= [];
        setPhase({ kind: "rec", left: Math.ceil(PREP_S + RECORD_S - s) });
        return;
      }
      window.clearInterval(recTimer.current);
      const got = recording.current ?? [];
      recording.current = null;
      setPhase(null);
      setRows((r) => [...r, { ...summarize(target, got), id: Date.now(), cfg: `${imgsz}px, ${blur ? "mờ mặt" : "không mờ"}` }]);
    };
    window.clearInterval(recTimer.current);
    recTimer.current = window.setInterval(tick, 100);
    tick();
  };

  const onKey = (type: "down" | "up") => (e: React.KeyboardEvent) => {
    const n = e.nativeEvent;
    keyEvents.current.push({ t: performance.now(), type, code: n.code || n.key, ime: n.isComposing || n.keyCode === 229 || n.key === "Process" });
  };

  const live = running && !starting;
  const canDetect = live && !!info?.yolo;
  return (
    <div className="precheck camtest">
      <div className="precheck-head">
        <div>
          <h1>Thử camera</h1>
          <p className="muted">Xem mô hình đang thấy gì và đo từng tình huống. Không tạo phiên thi, không lưu ảnh.</p>
        </div>
        <Link to="/"><button className="ghost"><Icon name="arrowLeft" size={16} />Trang chủ</button></Link>
      </div>
      <Err msg={err} />
      {info && !info.yolo && <Alert tone="warn">Server chưa có mô hình YOLO (<code>backend/models/proctor_yolo.onnx</code>), nên chỉ thử được khuôn mặt và nhịp gõ.</Alert>}

      <div className="stats">
        <StatCard icon="cpu" label="Nhận diện vật thể" value={`${perf.yoloFps.toFixed(1)} fps`} small
          hint={cfg.mode === "exam" ? "Như giờ thi: khoảng 2 giây một khung" : `Mô hình ${perf.serverMs.toFixed(0)} ms, cả vòng ${perf.roundMs.toFixed(0)} ms`} />
        <StatCard icon="user" label="Dò khuôn mặt" value={`${perf.faceFps.toFixed(1)} fps`} small
          hint={cfg.mode === "exam" ? "Như giờ thi: 1 khung mỗi giây" : `${perf.faceMs.toFixed(1)} ms mỗi khung, trang giới hạn 15 fps`} />
        <StatCard icon="camera" label="Camera" value={`${perf.camFps.toFixed(0)} fps`} small hint={perf.size || "Chưa bật"} />
        <StatCard icon="activity" label="Điểm luật (2 giây gần nhất)" small
          tone={rules.score >= (info?.flag_threshold ?? 60) ? "bad" : undefined} hint={`Gắn cờ từ ${info?.flag_threshold ?? 60}`}>
          <RiskBar value={live ? rules.score : 0} threshold={info?.flag_threshold} />
        </StatCard>
      </div>

      <div className="camtest-grid">
        <Card title="Camera" actions={running
          ? <button className="secondary sm" onClick={() => setRunning(false)}><Icon name="pause" size={15} />Tắt camera</button>
          : <button className="sm" disabled={!info} onClick={start}><Icon name="camera" size={15} />Bật camera</button>}>
          <div className="cam-wrap">
            <video ref={video} className="cam-preview" muted playsInline />
            <canvas ref={overlay} className="cam-overlay" />
            {!live && <div className="cam-idle">{starting ? "Đang mở camera và tải bộ dò mặt…" : "Camera đang tắt"}</div>}
            {phase && <div className={`cam-count ${phase.kind}`}>{phase.kind === "prep" ? `Chuẩn bị ${phase.left}` : `Đang đo ${phase.left}s`}</div>}
          </div>
          <div className="camtest-options">
            <Choice label="Nhịp chạy" value={cfg.mode} disabled={!!phase} onChange={(mode) => setCfg({ ...cfg, mode })}
              options={[["fast", "Nhanh nhất"], ["exam", "Như giờ thi"]]} />
            <Choice label="Cỡ ảnh" value={cfg.imgsz} disabled={!!phase || !info?.dynamic_size} onChange={(imgsz) => setCfg({ ...cfg, imgsz })}
              options={[[320, "320 px"], [480, "480 px"], [640, "640 px"]]} />
            <Choice label="Khuôn mặt" value={cfg.blur ? 1 : 0} disabled={!!phase} onChange={(b) => setCfg({ ...cfg, blur: !!b })}
              options={[[1, "Làm mờ"], [0, "Không mờ"]]} />
            <Choice label="Vẽ hộp từ" value={cfg.conf} disabled={false} onChange={(conf) => setCfg({ ...cfg, conf })}
              options={[[0.1, "0,10"], [0.25, "0,25"], [0.5, "0,50"]]} />
          </div>
          <p className="muted">Giờ thi dùng {info?.frame_width ?? 320} px và làm mờ mặt. Các lựa chọn khác chỉ để so sánh.</p>
        </Card>

        <Card title="Tín hiệu" subtitle="Vạch đứng là ngưỡng của luật (0,50)."
          actions={<button className="ghost sm" onClick={() => setPeaks({})}>Xóa đỉnh</button>}>
          {SIGNALS.map((s) => {
            const x = live ? signals[s.key] ?? 0 : 0;
            const known = s.kind === "face" || !!info?.yolo;
            return (
              <div key={s.key} className={`sig ${x >= RULE_CONF ? "hit" : ""}`}>
                <span>{s.label}</span>
                <span className="sig-bar"><i style={{ width: pct(x) }} />{s.kind === "object" && <u />}</span>
                <span className="num">{!known ? "–" : s.kind === "face" ? (x ? "Có" : "Không") : x.toFixed(2)}</span>
                <span className="num muted">{s.kind === "object" && known ? `đỉnh ${(peaks[s.key] ?? 0).toFixed(2)}` : ""}</span>
              </div>
            );
          })}
          <h3>Luật đang trúng</h3>
          {live && rules.reasons.length
            ? <div className="cluster">{rules.reasons.map((r) => <Badge key={r.code} tone="bad">{r.label} (+{Math.round(r.weight * 100)})</Badge>)}</div>
            : <p className="muted">Chưa có luật nào.</p>}
        </Card>
      </div>

      <Card title="Đo từng tình huống" subtitle={`Chọn tình huống, bấm đo, có ${PREP_S} giây chuẩn bị rồi giữ nguyên trong ${RECORD_S} giây.`}>
        <div className="row">
          <div>
            <label htmlFor="target">Tình huống đang làm trước camera</label>
            <select id="target" value={target} disabled={!!phase} onChange={(e) => setTarget(e.target.value)}>
              {SIGNALS.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
              <option value={CLEAN}>{labelOf(CLEAN)}</option>
            </select>
          </div>
          <button className="shrink" disabled={!canDetect || !!phase} onClick={record}><Icon name="play" size={15} />Đo {RECORD_S} giây</button>
          <button className="secondary shrink" disabled={!rows.length} onClick={() => saveCsv(rows)}><Icon name="download" size={15} />Tải CSV</button>
        </div>
        {rows.length ? (
          <div className="table-wrap" style={{ marginTop: 14 }}>
            <table>
              <thead><tr><th>Tình huống</th><th>Cấu hình</th><th>Số khung</th><th>Vượt 0,50</th><th>Vượt 0,25</th><th>Cao nhất</th><th>Báo nhầm lớp khác</th><th /></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.id}>
                    <td>{labelOf(r.target)}</td>
                    <td className="num">{r.cfg}</td>
                    <td className="num">{r.frames}</td>
                    <td className="num"><b>{r.target ? pct(r.hit) : "–"}</b></td>
                    <td className="num">{r.target ? pct(r.hitLow) : "–"}</td>
                    <td className="num">{r.target ? r.max.toFixed(2) : "–"}</td>
                    <td>{r.others.length ? r.others.map((o) => `${labelOf(o.key)} ${pct(o.rate)}`).join(", ") : "Không"}</td>
                    <td><button className="ghost sm" aria-label="Xóa dòng" onClick={() => setRows(rows.filter((x) => x.id !== r.id))}><Icon name="trash" size={15} /></button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <Empty icon="chart" title="Chưa có lần đo nào">Bật camera, chọn tình huống rồi bấm đo.</Empty>}
      </Card>

      <Card title="Thử nhịp gõ" subtitle="Gõ khi camera đang bật. Số liệu cập nhật mỗi 2 giây; chỉ dùng thời điểm phím, không đọc nội dung.">
        <textarea rows={3} placeholder="Gõ thử một đoạn ở đây…" aria-label="Ô gõ thử" disabled={!live} onKeyDown={onKey("down")} onKeyUp={onKey("up")}
          onInput={(e) => { const n = e.nativeEvent as InputEvent; if (n.inputType === "insertText" && n.data) typed.current.chars += n.data.length; }}
          onCompositionEnd={(e) => { typed.current.compositions++; typed.current.chars += e.data.length; }} />
        <div className="stats" style={{ margin: "14px 0 0" }}>
          <StatCard icon="list" small label="Phím trong 2 giây" value={keys.keys ?? 0} hint={`${keyInfo.total} phím từ lúc bật camera`} />
          <StatCard icon="info" small label="Phím bộ gõ bị loại" value={keyInfo.total ? pct(keyInfo.ime / keyInfo.total) : "–"} hint="Phím ảo của bộ gõ tiếng Việt" />
          <StatCard icon="clock" small label="Giữ phím / nhịp cá nhân" value={(keys.dwell_rel ?? 0).toFixed(2)}
            hint={keyInfo.warm >= MIN_WARM_KEYS ? "1,00 là nhịp thường ngày" : `Đang học nhịp: ${keyInfo.warm}/${MIN_WARM_KEYS} phím`} />
          <StatCard icon="activity" small label="Độ thất thường nhịp" value={(keys.flight_cv ?? 0).toFixed(2)} hint="Dưới 0,50 là đều như chép" />
          <StatCard icon="trash" small label="Tỉ lệ phím xóa" value={pct(keys.backspace_ratio ?? 0)} hint="Dưới 2% là ít sửa" />
        </div>
      </Card>
    </div>
  );
}

function Choice<T extends string | number>({ label, value, options, disabled, onChange }: {
  label: string; value: T; options: [T, string][]; disabled: boolean; onChange: (v: T) => void;
}) {
  return (
    <div role="group" aria-label={label}>
      <div className="stat-label">{label}</div>
      <div className="segmented">
        {options.map(([v, text]) => (
          <button key={v} className={v === value ? "active" : ""} aria-pressed={v === value} disabled={disabled} onClick={() => onChange(v)}>{text}</button>
        ))}
      </div>
    </div>
  );
}

/** Vẽ hộp mặt và hộp vật thể. Video hiển thị kiểu gương nên lật tọa độ ngang; chữ thì không lật. */
function drawBoxes(c: HTMLCanvasElement, v: HTMLVideoElement, faces: Face[], boxes: Box[]) {
  const W = (c.width = v.videoWidth || 640);
  const H = (c.height = v.videoHeight || 480);
  const ctx = c.getContext("2d")!;
  ctx.lineWidth = 2;
  ctx.font = "600 14px system-ui, sans-serif";
  const rect = (x1: number, y1: number, x2: number, y2: number, color: string, text: string) => {
    const x = (1 - x2) * W;
    const y = y1 * H;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, (x2 - x1) * W, (y2 - y1) * H);
    const w = ctx.measureText(text).width + 10;
    const ty = y >= 20 ? y - 20 : y;
    ctx.fillStyle = color;
    ctx.fillRect(x - 1, ty, w, 20);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 4, ty + 15);
  };
  for (const f of faces) rect(f.x, f.y, f.x + f.w, f.y + f.h, "#475569", "Mặt");
  for (const b of boxes) {
    const st = GROUP_STYLE[b.group] || { label: b.label, color: "#475569" };
    rect(b.box[0], b.box[1], b.box[2], b.box[3], st.color, `${st.label} ${b.conf.toFixed(2)}`);
  }
}

function saveCsv(rows: SavedRow[]) {
  const q = (s: string | number) => `"${String(s).replace(/"/g, '""')}"`;
  const lines = [["tinh_huong", "cau_hinh", "so_khung", "vuot_0.50", "vuot_0.25", "cao_nhat", "bao_nham"].join(",")];
  for (const r of rows) {
    lines.push([labelOf(r.target), r.cfg, r.frames, r.target ? r.hit.toFixed(3) : "", r.target ? r.hitLow.toFixed(3) : "",
      r.target ? r.max.toFixed(3) : "", r.others.map((o) => `${o.key}=${o.rate.toFixed(3)}`).join("; ")].map(q).join(","));
  }
  const url = URL.createObjectURL(new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = "thu_camera.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
