/**
 * Clip bằng chứng (video + âm thanh) bằng bộ đệm vòng trên máy thí sinh.
 *
 * Máy ghi LIÊN TỤC nhưng chỉ GIỮ ~15 giây gần nhất trong RAM — bình thường không gửi gì. Khi có sự kiện (không tập
 * trung vào màn hình, nhiều khuôn mặt, có tiếng nói, server yêu cầu...), các đoạn phủ PRE_ROLL giây trước + POST_ROLL
 * giây sau được gửi lên `/api/exam/clip`. Server chỉ giữ lâu dài nếu phiên bị gắn cờ (services/clips.py).
 *
 * MediaRecorder cắt theo `timeslice` thì chỉ mảnh đầu có header WebM, mảnh sau không phát riêng được, nên ở đây mỗi
 * đoạn là một MediaRecorder riêng (file WebM độc lập ~SEGMENT_MS). Bộ ghi kế tiếp khởi động TRƯỚC khi dừng bộ ghi cũ
 * để giữa hai đoạn không bị hở.
 */
import { api } from "../api.ts";

export const PRE_ROLL = 10;      // giây trước sự kiện
export const POST_ROLL = 10;     // giây sau sự kiện
export const SEGMENT_MS = 4000;  // độ dài một đoạn
export const MAX_CLIP = 40;      // giây: sự kiện kéo dài (quay mặt đi 2 phút) không biến thành gửi video liên tục
export const CLIP_GAP = 15;      // giây nghỉ tối thiểu giữa hai clip
const MAX_QUEUE = 8;             // đoạn chờ gửi (mất mạng) tối đa; quá thì bỏ đoạn cũ nhất — không ảnh hưởng chấm điểm

export type SegmentInfo = { id: number; t0: number; t1: number };
export type UploadItem<S extends SegmentInfo> = { seg: S; clipId: string; why: string; seq: number };

/**
 * Quyết định đoạn nào phải gửi — hàm thuần, không đụng tới MediaRecorder (có test ở tests/clips.test.ts).
 * `t` là giây kể từ đầu phiên (cùng thang với cửa sổ đặc trưng và khung hình).
 */
export class ClipPlanner<S extends SegmentInfo> {
  private ring: S[] = [];
  private sent = new Set<number>();
  private capture: { id: string; why: string; from: number; until: number; seq: number } | null = null;
  private lastEnd = -Infinity;
  private n = 0;

  private pre: number;
  private post: number;
  private segSeconds: number;
  private maxClip: number;
  private gap: number;

  // không dùng "private x" trong tham số: `node --test` chỉ bỏ kiểu TypeScript chứ không dịch cú pháp đó
  constructor(pre = PRE_ROLL, post = POST_ROLL, segSeconds = SEGMENT_MS / 1000, maxClip = MAX_CLIP, gap = CLIP_GAP) {
    this.pre = pre;
    this.post = post;
    this.segSeconds = segSeconds;
    this.maxClip = maxClip;
    this.gap = gap;
  }

  /** Có sự kiện lúc `now`: mở clip mới (hoặc kéo dài clip đang mở) và trả các đoạn đã ghi cần gửi ngay. */
  trigger(now: number, why: string): UploadItem<S>[] {
    if (this.capture && now - this.pre <= this.capture.until) {
      // sự kiện dồn dập: gộp thành một clip, nhưng không dài quá maxClip giây
      this.capture.until = Math.min(Math.max(this.capture.until, now + this.post), this.capture.from + this.maxClip);
    } else if (now < this.lastEnd + this.gap) {
      return [];
    } else {
      this.capture = { id: `${why.slice(0, 8)}${++this.n}${Math.round(now)}`, why, from: now - this.pre, until: now + this.post, seq: 0 };
    }
    const c = this.capture;
    return this.ring.filter((s) => s.t1 > c.from && s.t0 < c.until && !this.sent.has(s.id)).map((s) => this.take(s));
  }

  /** Một đoạn vừa ghi xong: giữ trong vòng; nếu đang có clip mở thì trả để gửi. */
  addSegment(seg: S): UploadItem<S>[] {
    this.ring.push(seg);
    this.prune(seg.t1);
    const c = this.capture;
    if (!c) return [];
    if (seg.t0 >= c.until) { this.capture = null; this.lastEnd = c.until; return []; }
    return seg.t1 > c.from && !this.sent.has(seg.id) ? [this.take(seg)] : [];
  }

  get active(): boolean { return this.capture !== null; }

  private take(s: S): UploadItem<S> {
    this.sent.add(s.id);
    const c = this.capture!;
    return { seg: s, clipId: c.id, why: c.why, seq: c.seq++ };
  }

  private prune(now: number) {
    const keepFrom = now - this.pre - this.segSeconds * 2;
    this.ring = this.ring.filter((s) => s.t1 >= keepFrom);
    if (this.sent.size > 200) this.sent = new Set([...this.sent].filter((id) => this.ring.some((s) => s.id === id)));
  }
}

type Segment = SegmentInfo & { blob: Blob };
type FaceLog = [number, number[][]];

function pickMime(audio: boolean): string {
  const opts = audio ? ["video/webm;codecs=vp8,opus", "video/webm;codecs=vp9,opus", "video/webm"] : ["video/webm;codecs=vp8", "video/webm"];
  return opts.find((m) => MediaRecorder.isTypeSupported(m)) || "";
}

/** Ghi camera (+ micro) thành các đoạn WebM độc lập, giữ trong vòng, gửi đoạn quanh sự kiện. */
export class ClipRecorder {
  private planner = new ClipPlanner<Segment>();
  private tracks: MediaStreamTrack[] = [];
  private rec: MediaRecorder | null = null;
  private timer = 0;
  private segId = 0;
  private stopped = false;
  private mime = "";
  private queue: { item: UploadItem<Segment>; tries: number }[] = [];
  private uploading = false;
  private faces: FaceLog[] = [];
  private lastSegmentDone: Promise<void> = Promise.resolve();
  uploaded = 0;
  dropped = 0;

  private stream: MediaStream;
  private opts: { audio: boolean; lowTier: boolean; elapsed: () => number };

  constructor(stream: MediaStream, opts: { audio: boolean; lowTier: boolean; elapsed: () => number }) {
    this.stream = stream;
    this.opts = opts;
  }

  static supported(): boolean {
    return typeof MediaRecorder !== "undefined" && typeof MediaRecorder.isTypeSupported === "function";
  }

  async start(): Promise<boolean> {
    if (!ClipRecorder.supported()) return false;
    const video = this.stream.getVideoTracks()[0]?.clone();
    if (!video) return false;
    // bản sao riêng của camera, hạ còn 320 px và 10–15 khung/giây để bộ mã hóa chạy nhẹ (camera gốc không đổi)
    await video.applyConstraints({ width: 320, height: 240, frameRate: this.opts.lowTier ? 10 : 15 }).catch(() => {});
    this.tracks = [video];
    const mic = this.opts.audio ? this.stream.getAudioTracks()[0]?.clone() : undefined;
    if (mic) this.tracks.push(mic);
    this.mime = pickMime(Boolean(mic));
    this.startSegment();
    return true;
  }

  /** Có sự kiện: gửi đoạn trước sự kiện đang giữ trong vòng, và các đoạn sau sự kiện khi ghi xong. */
  capture(why: string): void {
    if (this.stopped || !this.tracks.length) return;
    this.enqueue(this.planner.trigger(this.opts.elapsed(), why));
  }

  /** Hộp khuôn mặt máy dò mỗi giây — gửi kèm đoạn clip để giám thị thấy khung mặt khi xem lại. */
  noteFaces(t: number, boxes: number[][]): void {
    this.faces.push([Math.round(t * 100) / 100, boxes]);
    if (this.faces.length > 90) this.faces.splice(0, this.faces.length - 90);
  }

  private startSegment() {
    const prev = this.rec;
    const rec = new MediaRecorder(new MediaStream(this.tracks), {
      ...(this.mime ? { mimeType: this.mime } : {}),
      videoBitsPerSecond: this.opts.lowTier ? 180_000 : 250_000, audioBitsPerSecond: 32_000,
    });
    const chunks: Blob[] = [];
    const t0 = this.opts.elapsed();
    let done: () => void = () => {};
    const finished = new Promise<void>((r) => { done = r; });
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = () => {
      const seg: Segment = { id: ++this.segId, t0, t1: this.opts.elapsed(), blob: new Blob(chunks, { type: rec.mimeType || "video/webm" }) };
      this.enqueue(this.planner.addSegment(seg));
      done();
    };
    rec.start();
    this.rec = rec;
    this.lastSegmentDone = finished;
    if (prev && prev.state !== "inactive") prev.stop();  // dừng đoạn cũ SAU khi đoạn mới đã chạy: không hở
    if (!this.stopped) this.timer = window.setTimeout(() => this.startSegment(), SEGMENT_MS);
  }

  private enqueue(items: UploadItem<Segment>[]) {
    for (const item of items) {
      this.queue.push({ item, tries: 0 });
      while (this.queue.length > MAX_QUEUE) { this.queue.shift(); this.dropped++; }
    }
    void this.pump();
  }

  private async pump() {
    if (this.uploading) return;
    this.uploading = true;
    try {
      while (this.queue.length) {
        const job = this.queue[0];
        const { seg, clipId, why, seq } = job.item;
        const fd = new FormData();
        fd.append("file", seg.blob, `${clipId}_${seq}.webm`);
        fd.append("meta", JSON.stringify({
          clip_id: clipId, seq, t0: seg.t0, t1: seg.t1, why, mime: seg.blob.type, audio: this.tracks.length > 1,
          faces: this.faces.filter(([t]) => t >= seg.t0 - 0.5 && t <= seg.t1 + 0.5),
        }));
        try {
          await api("candidate", "/api/exam/clip", { method: "POST", body: fd });
          this.queue.shift();
          this.uploaded++;
        } catch (e: any) {
          const status = e?.status ?? 0;
          if ((status >= 400 && status < 500) || ++job.tries >= 3) { this.queue.shift(); this.dropped++; continue; }
          await new Promise((r) => setTimeout(r, 2000 * job.tries));  // mất mạng: thử lại, quá 3 lần thì bỏ
        }
      }
    } finally {
      this.uploading = false;
    }
  }

  /** Nộp bài: dừng ghi, chờ đoạn cuối và gửi nốt (tối đa ~4 giây), rồi trả camera/micro bản sao. */
  async stop(): Promise<void> {
    if (this.stopped) return;
    this.stopped = true;
    clearTimeout(this.timer);
    if (this.rec && this.rec.state !== "inactive") this.rec.stop();
    await Promise.race([this.lastSegmentDone, new Promise((r) => setTimeout(r, 1500))]);
    const deadline = Date.now() + 4000;
    while ((this.queue.length || this.uploading) && Date.now() < deadline) await new Promise((r) => setTimeout(r, 200));
    for (const t of this.tracks) t.stop();
    this.tracks = [];
  }
}
