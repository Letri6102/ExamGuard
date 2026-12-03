/**
 * Ghi video đoạn vi phạm.
 *
 * **Máy thí sinh ghi, không phải server.** Server không có cách nào tự quay: trong giờ thi nó chỉ nhận 54 số
 * mỗi 2 giây và vài khung JPEG rời. Luồng camera chỉ tồn tại trong trình duyệt của thí sinh, nên mọi thứ muốn
 * thành video đều phải được ghi tại đó rồi tải lên. Server gánh phần **nhận, lưu, phục vụ lại** cho giám thị.
 *
 * **Không quay suốt buổi thi.** `MediaRecorder` chạy liên tục nhưng cắt thành từng đoạn ngắn và chỉ giữ vài đoạn
 * gần nhất **trong RAM**; không có vi phạm thì đoạn cũ bị ghi đè rồi biến mất. Có vi phạm mới tải lên: vài đoạn
 * trước + vài đoạn sau. Chi phí vì vậy tính theo số vi phạm, không theo thời lượng bài thi.
 *
 * **Vì sao cắt đoạn chứ không ghép một file:** các mảnh sau của một lần ghi WebM không tự phát được (chỉ mảnh đầu
 * có header EBML, và cluster không chắc bắt đầu bằng keyframe). Ghép lại dễ ra video vỡ hình — thứ tệ nhất cho
 * một bằng chứng. Mỗi đoạn ở đây là **một file WebM hoàn chỉnh**, tự phát được.
 *
 * **Chỉ có hình, không có tiếng.** Micro vẫn chỉ dùng để tính tỉ lệ có tiếng nói; âm thanh không bao giờ rời máy.
 */

export const SEG_MS = 5000;        // độ dài một đoạn
export const PRE_SEGS = 2;         // số đoạn giữ sẵn (10 giây trước)
export const POST_SEGS = 2;        // số đoạn ghi thêm sau vi phạm (10 giây sau)

type Seg = { t: number; blob: Blob };

function pickMime(): string {
  const want = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"];
  for (const m of want) {
    if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported?.(m)) return m;
  }
  return "";
}

export class ClipRecorder {
  private rec: MediaRecorder | null = null;
  private ring: Seg[] = [];
  private segStart = 0;
  private pending: { why: string; cid: string; left: number }[] = [];
  private stopped = false;
  readonly mime: string;

  /** `elapsed` trả về giây tính từ lúc bắt đầu làm bài; `upload` tải một đoạn lên server. */
  constructor(private stream: MediaStream, private elapsed: () => number,
              private upload: (seg: Seg, why: string, cid: string, part: number) => void) {
    this.mime = pickMime();
  }

  get supported(): boolean {
    return typeof MediaRecorder !== "undefined" && this.mime !== "" && this.stream.getVideoTracks().length > 0;
  }

  start(): boolean {
    if (!this.supported || this.rec) return false;
    // Chỉ lấy track hình: tiếng không rời máy.
    const videoOnly = new MediaStream(this.stream.getVideoTracks());
    try {
      this.rec = new MediaRecorder(videoOnly, { mimeType: this.mime, videoBitsPerSecond: 500_000 });
    } catch {
      this.rec = null;
      return false;
    }
    this.rec.ondataavailable = (e) => this.onSegment(e.data);
    this.segStart = this.elapsed();
    this.rec.start();
    this.cycle();
    return true;
  }

  /** Dừng rồi bật lại ngay: mỗi lần dừng sinh ra một file WebM trọn vẹn. */
  private cycle() {
    if (this.stopped) return;
    window.setTimeout(() => {
      if (this.stopped || !this.rec) return;
      try {
        if (this.rec.state === "recording") this.rec.stop();
      } catch {
        /* bỏ qua */
      }
      if (this.stopped) return;
      try {
        this.segStart = this.elapsed();
        this.rec.start();
      } catch {
        /* camera đã tắt */
        return;
      }
      this.cycle();
    }, SEG_MS);
  }

  private onSegment(blob: Blob) {
    if (!blob || !blob.size) return;
    const seg: Seg = { t: Math.max(this.segStart, 0), blob };
    // đoạn nào đang được một vi phạm chờ thì tải lên, còn lại chỉ nằm trong RAM
    for (const p of this.pending) {
      if (p.left > 0) {
        p.left--;
        this.upload(seg, p.why, p.cid, PRE_SEGS + (POST_SEGS - 1 - p.left));
      }
    }
    this.pending = this.pending.filter((p) => p.left > 0);
    this.ring.push(seg);
    while (this.ring.length > PRE_SEGS) this.ring.shift();
  }

  /** Có vi phạm: tải các đoạn đang giữ (phần trước) và đặt lịch tải các đoạn kế tiếp (phần sau). */
  capture(why: string, cid: string): number {
    if (!this.rec || this.stopped) return 0;
    const pre = this.ring.slice();
    pre.forEach((seg, i) => this.upload(seg, why, cid, i));
    this.pending.push({ why, cid, left: POST_SEGS });
    return pre.length;
  }

  /** Nộp bài: chốt đoạn đang ghi dở để phần sau của vi phạm cuối không mất. */
  stop(): void {
    if (this.stopped) return;
    this.stopped = true;
    try {
      if (this.rec && this.rec.state === "recording") this.rec.stop();
    } catch {
      /* bỏ qua */
    }
    this.rec = null;
  }
}
