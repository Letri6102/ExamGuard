/**
 * Điều phối giám sát trên máy thí sinh (chỉ việc nhẹ; phần nặng ở server):
 *   BlazeFace 1 fps · VAD · nhịp gõ · sự kiện trình duyệt  -> vector 54 chiều mỗi 2 giây
 *   khung 320px (480px nếu mô hình cần), không làm mờ mặt, khoảng 2 giây một lần (SAMPLE_FRAME_SECONDS ở server)
 *   + chùm khung ±10 giây quanh sự kiện (kèm hộp khuôn mặt để giám thị xem lại bằng chứng có vẽ khung)
 *   clip video + âm thanh: ghi liên tục vào bộ đệm vòng 15 giây (không gửi); sự kiện -> gửi 10 s trước + 10 s sau
 *   (chỉ khi kỳ thi bật và thí sinh đã đồng ý — xem clips.ts)
 *   ảnh crop mặt mỗi 1–3 phút (ngẫu nhiên) + khi mặt xuất hiện lại -> FaceReg xác thực lại
 *   watchdog: giao diện làm bài chậm -> giảm tần suất (vẫn một luồng duy nhất)
 */
import schema from "../../../shared/feature_schema.json";
import { api } from "../api";
import { AudioMonitor } from "./audio";
import { BrowserGuard, type GuardEvent } from "./browser";
import { ClipRecorder } from "./clips";
import { cameraFrame, faceCrop, FaceTracker, pose, type Face } from "./face";
import { faceWindow, type FaceSample } from "./features";
import { Transport, type NetStatus } from "./transport";
import { WarningDetector, warningForGuardEvent, WarningPolicy, type WarningCode } from "./warnings";

/** Một cảnh báo cần hiện cho thí sinh (đã qua chính sách thời gian chờ / nâng mức). */
export type CandidateWarning = { code: WarningCode; count: number; mode: "toast" | "modal"; source: "client" | "server"; text?: string };

export type AnswerFeatures = () => Record<string, number>;

/** Tính năng AI bật/tắt theo kỳ thi (server: services/ai_features.py). Khóa thiếu = bật. */
export type AiFeatures = Partial<Record<"face" | "audio" | "browser" | "keystroke" | "objects" | "clips" | "reverify" | "fusion" | "warnings", boolean>>;

export type MonitorStatus = {
  net: NetStatus;
  faces: number;
  audio: string;
  fullscreen: boolean;
  lagMs: number;
  framesSent: number;
  lastIdentity: string;
  windowsSent: number;
  degraded: boolean;
  recording: boolean;
};

type Opts = {
  token: string;
  attemptId: number;
  stream: MediaStream;
  video: HTMLVideoElement;
  tracker: FaceTracker;
  answerFeatures: AnswerFeatures;
  questionArea: () => HTMLElement | null;
  reverify: { min: number; max: number };
  lowTier: boolean;
  frameWidth?: number;       // bề ngang khung gửi cho YOLO, theo mô hình server đang chạy
  sampleSeconds?: number;    // nhịp gửi khung mẫu, do server quyết
  features?: AiFeatures;
  /** Ghi clip bằng chứng: kỳ thi bật "clips" VÀ thí sinh đã đồng ý (server cũng kiểm tra lại). */
  recording?: boolean;
  onStatus: (s: MonitorStatus) => void;
  onEvent?: (e: GuardEvent) => void;
  onWarning?: (w: CandidateWarning) => void;
  warnings?: { enabled: boolean; cooldown: number; counts: Record<string, number>; save: (c: Record<string, number>) => void };
};

const WINDOW_MS = (schema.window_seconds || 2) * 1000;
const rand = (a: number, b: number) => a + Math.random() * (b - a);

// Đoạn bằng chứng quanh một sự kiện: 10 giây trước + 10 giây sau, mỗi giây một khung (máy yếu: 2 giây).
const BURST_PRE_S = 10;
const BURST_POST_S = 10;
const BURST_STEP_MS = 1000;
const BURST_STEP_SLOW_MS = 2000;

export class ExamMonitor {
  private o: Opts;
  private t0 = performance.now();
  private transport: Transport;
  private audio = new AudioMonitor();
  private guard: BrowserGuard;
  private faceSamples: FaceSample[] = [];
  private lastFaces: Face[] = [];
  private timers: number[] = [];
  private windowIndex = 0;
  private faceInterval = 1000;
  private missingSince = 0;
  private awaySince = 0;
  private burstUntil = 0;
  private preroll: { t: number; b64: string; faces: number[][] }[] = [];   // 10 giây gần nhất, GIỮ TRÊN MÁY, chưa gửi đi đâu
  private burstSeq = 0;
  private burstCid = "";
  private burstAt = -1e9;
  private lagMax = 0;
  private lastRaf = 0;
  private rafId = 0;
  private busyMs = 0;
  private stopped = false;
  private extraEvents: GuardEvent[] = [];
  private detector = new WarningDetector();
  private policy: WarningPolicy;
  private clips: ClipRecorder | null = null;
  status: MonitorStatus = { net: "offline", faces: 0, audio: "off", fullscreen: false, lagMs: 0, framesSent: 0,
    lastIdentity: "", windowsSent: 0, degraded: false, recording: false };

  /** Tính năng có bật cho kỳ thi này không (mặc định bật). */
  private on = (k: keyof AiFeatures) => this.o.features?.[k] ?? true;

  constructor(o: Opts) {
    this.o = o;
    this.transport = new Transport(o.token, o.attemptId, (s) => this.update({ net: s }),
      (code, text) => this.warn(code, "server", text), (why) => this.evidence(why));
    const w = o.warnings || { enabled: true, cooldown: 30, counts: {}, save: () => {} };
    this.policy = new WarningPolicy(w.cooldown, w.counts, w.save);
    this.guard = new BrowserGuard({
      questionArea: o.questionArea, t0: this.t0, onReturn: () => { if (this.on("browser")) this.evidence("return"); },
      onEvent: (e) => {
        const code = this.on("browser") ? warningForGuardEvent(e.k, e.d) : null;
        if (code) this.warn(code, "client");
        o.onEvent?.(e);
      },
      warmupSeconds: schema.privacy.warmup_seconds, epsilon: schema.privacy.keystroke_laplace_epsilon,
      quantize: schema.privacy.keystroke_quantize,
    });
    if (o.lowTier) this.faceInterval = 1500;
  }

  private elapsed = () => (performance.now() - this.t0) / 1000;


  /** Hiện cảnh báo cho thí sinh (theo chính sách) và ghi lại vào dòng thời gian cho giám thị. */
  warn(code: WarningCode, source: "client" | "server", text?: string): void {
    if (this.stopped || !(this.o.warnings?.enabled ?? true) || !this.o.onWarning) return;
    const d = this.policy.decide(code, this.elapsed());
    if (!d.show) return;
    this.extraEvents.push({ t: Math.round(this.elapsed() * 10) / 10, k: "warning",
      d: { code, n: d.count, src: source, mode: d.mode, ...(text ? { text: text.slice(0, 300) } : {}) } });
    this.o.onWarning({ code, count: d.count, mode: d.mode, source, text });
  }

  /** Thí sinh bấm "Tôi đã hiểu". */
  ackWarning(code: WarningCode): void {
    this.extraEvents.push({ t: Math.round(this.elapsed() * 10) / 10, k: "warning_ack", d: { code } });
  }

  private update(p: Partial<MonitorStatus>) {
    this.status = { ...this.status, ...p };
    this.o.onStatus(this.status);
  }

  async start(): Promise<void> {
    this.guard.attach();
    // không chờ: một số trình duyệt/khung nhúng không bao giờ trả lời yêu cầu toàn màn hình
    this.guard.requestFullscreen().then(() => this.update({ fullscreen: this.guard.isFullscreen() }));
    this.transport.start();
    // VAD tải mô hình ở nền; giám sát hình ảnh/trình duyệt chạy ngay
    if (this.on("audio")) this.audio.start(this.o.stream, !this.o.lowTier).catch(() => {}).then(() => this.update({ audio: this.audio.mode }));
    if (this.o.recording && this.on("clips") && ClipRecorder.supported()) {
      const rec = new ClipRecorder(this.o.stream, { audio: this.on("audio"), lowTier: this.o.lowTier, elapsed: this.elapsed });
      this.clips = rec;
      rec.start().catch(() => false).then((ok) => { if (!ok) this.clips = null; this.update({ recording: ok }); });
    }
    const rafLoop = (t: number) => {
      const gap = t - this.lastRaf;
      // tab bị ẩn thì trình duyệt ngừng vẽ: không tính là máy chậm
      if (this.lastRaf && !document.hidden && gap < 2000) this.lagMax = Math.max(this.lagMax, gap - 16.7);
      this.lastRaf = t;
      this.rafId = requestAnimationFrame(rafLoop);
    };
    this.rafId = requestAnimationFrame(rafLoop);
    this.o.stream.getVideoTracks().forEach((tr) => tr.addEventListener("ended", () => this.warn("CAMERA_OFF", "client")));
    // Dò mặt vẫn chạy khi tắt "face" nếu còn gửi ảnh (hộp mặt vẽ lên ảnh bằng chứng) hoặc còn xác thực lại (cắt ảnh mặt)
    if (this.on("face") || this.on("objects") || this.on("reverify")) this.loopFace();
    if (this.on("objects")) this.loopPreroll();  // tắt thì không có khung nào rời máy, nên cũng không cần đệm
    this.timers.push(window.setInterval(() => this.emitWindow(), WINDOW_MS));
    if (this.on("objects")) this.scheduleSample();
    if (this.on("reverify")) this.scheduleReverify(rand(20, 40));
  }

  // ------------------------------------------------------------ khuôn mặt 1 fps
  private loopFace() {
    if (this.stopped) return;
    const t = performance.now();
    const faces = this.o.tracker.detect(this.o.video);
    this.busyMs += performance.now() - t;
    this.lastFaces = faces;
    const now = this.elapsed();
    this.clips?.noteFaces(now, boxesOf(faces));
    if (!this.on("face")) {  // chỉ giữ khung mặt cho hộp bằng chứng / crop; không đặc trưng, không chùm, không cảnh báo
      if (faces.length && this.missingSince && now - this.missingSince >= 5) this.reverify("reappear");
      this.missingSince = faces.length ? 0 : this.missingSince || now;
      this.timers.push(window.setTimeout(() => this.loopFace(), this.faceInterval));
      return;
    }
    const main = faces[0];
    const p = main ? pose(main) : { yaw: 0, pitch: 0 };
    this.faceSamples.push({ t: now, count: faces.length, yaw: p.yaw, pitch: p.pitch,
      cx: main ? main.x + main.w / 2 : 0, cy: main ? main.y + main.h / 2 : 0, size: main ? main.w * main.h : 0,
      conf: main?.score ?? 0 });
    // sự kiện -> chùm khung để server kiểm tra ngay
    if (!faces.length) {
      if (!this.missingSince) this.missingSince = now;
      if (now - this.missingSince > 3) this.evidence("no_face");
    } else {
      if (this.missingSince && now - this.missingSince >= 5) this.reverify("reappear");
      this.missingSince = 0;
    }
    if (faces.length >= 2) this.evidence("multi_face");
    const turned = !!main && (Math.abs(p.yaw) > 30 || Math.abs(p.pitch) > 25);
    for (const code of this.detector.face(now, faces.length, turned)) this.warn(code, "client");
    const away = main && (Math.abs(p.yaw) > 30 || Math.abs(p.pitch) > 25);
    if (away) {
      if (!this.awaySince) this.awaySince = now;
      if (now - this.awaySince > 3) this.evidence("head_away");
    } else this.awaySince = 0;
    this.update({ faces: faces.length });
    this.timers.push(window.setTimeout(() => this.loopFace(), this.faceInterval));
  }

  // ------------------------------------------------------------ khung camera
  private async sendFrame(hi: boolean, why: string, cid = "") {
    const t = performance.now();
    const faces = this.lastFaces;
    const blob = await cameraFrame(this.o.video, this.o.frameWidth);
    this.busyMs += performance.now() - t;
    if (!blob) return;
    const b64 = await blobToB64(blob);
    // tọa độ hộp mặt (chuẩn hóa) để vẽ khung lên ảnh bằng chứng
    this.transport.sendFrame(b64, this.elapsed(), hi, why, cid, boxesOf(faces));
    this.update({ framesSent: this.transport.framesSent });
  }

  /** Khoảng cách giữa hai khung của đoạn bằng chứng (ms). Máy yếu/đang chậm thì thưa hơn. */
  private burstStep(): number {
    return this.status.degraded || this.o.lowTier ? BURST_STEP_SLOW_MS : BURST_STEP_MS;
  }

  /**
   * Vòng đệm "phần trước": liên tục chụp khung vào RAM và **không gửi đi đâu**.
   * Nhờ nó mà lúc phát hiện gian lận vẫn có được 10 giây TRƯỚC đó — kể cả khi chính server phát hiện
   * (điện thoại, màn hình phụ) và chỉ xin được đoạn sau khi khung mẫu đã đi tới nơi.
   * Khung rời khỏi máy chỉ khi có sự kiện; không có sự kiện thì đệm cũ bị ghi đè rồi biến mất.
   */
  private loopPreroll() {
    if (this.stopped) return;
    const step = this.burstStep();
    this.timers.push(window.setTimeout(async () => {
      if (!this.stopped) {
        try {
          const faces = this.lastFaces;
          const blob = await cameraFrame(this.o.video, this.o.frameWidth);
          if (blob) {
            const now = this.elapsed();
            this.preroll.push({ t: now, b64: await blobToB64(blob), faces: boxesOf(faces) });
            while (this.preroll.length && now - this.preroll[0].t > BURST_PRE_S) this.preroll.shift();
          }
        } catch {
          /* một khung hỏng không được làm chết vòng lặp */
        }
      }
      this.loopPreroll();
    }, step));
  }

  private scheduleSample() {
    if (this.stopped) return;
    const every = (this.o.sampleSeconds ?? 2) * (this.o.lowTier ? 2 : 1);
    const delay = (this.status.degraded ? Math.max(rand(10, 15), every) : every * rand(0.75, 1.25)) * 1000;
    this.timers.push(window.setTimeout(async () => {
      await this.sendFrame(false, "sample").catch(() => {});
      this.scheduleSample();
    }, delay));
  }

  /** Có sự kiện đáng lưu bằng chứng (không tập trung vào màn hình, nhiều mặt, tiếng nói...): chùm ảnh + clip. */
  private evidence(why: string) {
    if (this.stopped) return;
    this.burst(why);
    this.clips?.capture(why);
  }

  /**
   * Chùm khung quanh sự kiện: 10 giây trước (lấy từ vòng đệm đã có sẵn) + 3 khung dày 400 ms ngay lúc phát hiện
   * + 10 giây sau. Tối đa một chùm mỗi 15 giây. Server chạy YOLO trên các khung này và giữ chúng khi có cờ.
   */
  burst(why: string) {
    const now = this.elapsed();
    if (now < this.burstUntil || this.stopped || !this.on("objects")) return;
    this.burstUntil = now + BURST_POST_S + 5;
    const cid = `${this.windowIndex}-${++this.burstSeq}`;
    this.burstCid = cid;
    this.burstAt = now;
    const pre = this.preroll.slice();
    this.extraEvents.push({ t: Math.round(now * 10) / 10, k: "burst",
      d: { why, cid, pre: pre.length, pre_s: BURST_PRE_S, post_s: BURST_POST_S } });
    // phần trước: đã nằm sẵn trong RAM, gửi ngay với đúng mốc thời gian lúc chụp
    for (const f of pre) this.transport.sendFrame(f.b64, f.t, true, why, cid, f.faces);
    this.update({ framesSent: this.transport.framesSent });
    // ngay tại sự kiện: 3 khung dày để nhìn rõ khoảnh khắc
    for (let i = 0; i < 3; i++) {
      this.timers.push(window.setTimeout(() => this.sendFrame(true, why, cid).catch(() => {}), i * 400));
    }
    // phần sau
    const step = this.burstStep();
    for (let dt = step; dt <= BURST_POST_S * 1000; dt += step) {
      this.timers.push(window.setTimeout(() => this.sendFrame(true, why, cid).catch(() => {}), dt));
    }
  }

  // ------------------------------------------------------------ xác thực lại bằng FaceReg
  private scheduleReverify(sec: number) {
    if (this.stopped) return;
    this.timers.push(window.setTimeout(() => this.reverify("periodic"), sec * 1000));
  }

  private reverifyBusy = false;

  async reverify(reason: "periodic" | "reappear") {
    if (this.stopped || !this.on("reverify")) return;
    if (this.reverifyBusy) {
      if (reason === "periodic") this.scheduleReverify(15); // không để mất lịch định kỳ
      return;
    }
    const face = this.lastFaces[0];
    if (!face || this.lastFaces.length !== 1) {
      if (reason === "periodic") this.scheduleReverify(15);
      return;
    }
    this.reverifyBusy = true;
    try {
      const blob = await faceCrop(this.o.video, face);
      if (!blob) return;
      const fd = new FormData();
      fd.append("image", blob, "face.jpg");
      fd.append("reason", reason);
      const r = await api("candidate", "/api/exam/reverify", { method: "POST", body: fd });
      this.update({ lastIdentity: r.status });
      if (r.status === "MISMATCH") this.warn("ID_MISMATCH", "client");
      if (reason === "periodic") this.scheduleReverify(r.next_in || rand(this.o.reverify.min, this.o.reverify.max));
    } catch {
      if (reason === "periodic") this.scheduleReverify(60);
    } finally {
      this.reverifyBusy = false;
    }
  }

  // ------------------------------------------------------------ vector 2 giây
  private emitWindow() {
    if (this.stopped) return;
    const t = performance.now();
    const face = faceWindow(this.faceSamples);
    const faceAvail = this.faceSamples.length > 0;
    this.faceSamples = [];
    const audio = this.audio.window();
    if (audio.available) {
      for (const code of this.detector.speech(audio.values.speech_ratio)) {
        this.warn(code, "client");
        this.evidence("speech");  // có tiếng nói kéo dài: clip có tiếng để giám thị nghe lại
      }
    }
    const g = this.guard.window();
    const browserOn = this.on("browser"), keyOn = this.on("keystroke");
    const answer = this.o.answerFeatures();
    const lag = Math.max(0, this.lagMax);
    this.lagMax = 0;
    const load = this.busyMs / WINDOW_MS;
    this.busyMs = 0;
    // watchdog: giao diện làm bài giật -> giảm tần suất
    const degraded = lag > 150 || load > 0.15;
    if (degraded !== this.status.degraded) this.faceInterval = degraded ? 2000 : this.o.lowTier ? 1500 : 1000;
    this.busyMs += performance.now() - t;
    const offline = this.transport.offlineInWindow || this.transport.status !== "online";
    this.transport.offlineInWindow = false;
    const w = {
      t: this.windowIndex++,
      // tính năng tắt: không gửi giá trị của nó, mask = 0 để server bỏ qua luật tương ứng
      v: { ...(this.on("face") ? face : {}), ...(audio.available ? audio.values : {}), ...(browserOn ? g.browser : {}),
        ...(keyOn ? g.keystroke : {}), ...answer, lag_ms: lag, offline: offline ? 1 : 0, monitor_load: load },
      m: { face: faceAvail && this.on("face") ? 1 : 0, audio: audio.available ? 1 : 0, browser: browserOn ? 1 : 0,
        keystroke: keyOn ? 1 : 0, answer: 1, system: 1 },
      ev: [...(browserOn ? g.events : []), ...this.extraEvents.splice(0)],
    };
    this.transport.pushWindow(w);
    this.update({ lagMs: Math.round(lag), fullscreen: this.guard.isFullscreen(), degraded, windowsSent: this.windowIndex });
  }

  requestFullscreen = () => this.guard.requestFullscreen();
  saveAnswer = (pos: number, value: unknown, seq: number) => this.transport.saveAnswer(pos, value, seq, this.elapsed());
  pendingAnswers = () => this.transport.pendingAnswers();

  async stop(): Promise<void> {
    if (this.stopped) return;
    this.emitWindow();
    // Nộp bài ngay giữa một đoạn bằng chứng: phần sau còn nằm trong đệm và sẽ mất theo trang. Gửi nốt.
    // Chỉ gửi khi đang có đoạn dở — không có sự kiện thì vẫn không có khung nào rời máy.
    const now = this.elapsed();
    if (this.burstCid && now - this.burstAt < BURST_POST_S + 2) {
      for (const f of this.preroll) {
        if (f.t >= this.burstAt) this.transport.sendFrame(f.b64, f.t, true, "submit", this.burstCid, f.faces);
      }
      this.update({ framesSent: this.transport.framesSent });
    }
    this.stopped = true;
    for (const id of this.timers) clearTimeout(id);
    cancelAnimationFrame(this.rafId);
    this.guard.detach();
    await this.audio.stop();
    await this.clips?.stop();  // gửi nốt đoạn sau sự kiện trước khi nộp bài (server chỉ nhận khi đang làm bài)
    await this.transport.flushAnswers();
    setTimeout(() => this.transport.close(), 1500); // cho cửa sổ cuối kịp gửi
  }
}

/** Tọa độ hộp mặt chuẩn hóa [x, y, w, h] — không có ảnh mặt. */
const boxesOf = (faces: Face[]) => faces.map((f) => [f.x, f.y, f.w, f.h].map((v) => Math.round(v * 1e4) / 1e4));

function blobToB64(b: Blob): Promise<string> {
  return new Promise((res, rej) => {
    const r = new FileReader();
    r.onload = () => res(String(r.result).split(",")[1] || "");
    r.onerror = () => rej(r.error);
    r.readAsDataURL(b);
  });
}
