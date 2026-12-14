import { useEffect, useMemo, useRef, useState } from "react";
import { apiBlob, fmtSec } from "../api";
import Icon from "./Icon";

export type Clip = { file: string; t: number; why: string; part: number; bytes: number };

/** Mã lý do (client và server dùng chung) -> câu tiếng Việt cho giám thị đọc. */
export const WHY_VI: Record<string, string> = {
  no_face: "Không thấy khuôn mặt",
  multi_face: "Có từ 2 khuôn mặt trong khung hình",
  head_away: "Quay đầu khỏi màn hình quá lâu",
  sample: "Khung mẫu ngẫu nhiên",
  return: "Quay lại sau khi rời trang thi",
  submit: "Đoạn cuối trước khi nộp bài",
  PHONE: "Phát hiện điện thoại",
  PERSON_EXTRA: "Phát hiện người thứ hai",
  HEADPHONE: "Phát hiện tai nghe",
  BOOK: "Phát hiện sách / tài liệu",
  SCREEN: "Phát hiện màn hình hoặc thiết bị khác",
  FLAGGED: "Phiên thi bị gắn cờ (nhiều dấu hiệu bất thường)",
};

export const whyLabel = (why: string) => WHY_VI[why] || why || "Không rõ lý do";

/** Mã đoạn nằm trong tên file `c<cid>_<giây>_p<phần>.webm`, dùng để gom các phần của cùng một vi phạm. */
function cidOf(file: string): string {
  return /^c([A-Za-z0-9_-]+)_/.exec(file)?.[1] || file;
}

export type ClipGroup = { cid: string; why: string; from: number; to: number; clips: Clip[] };

export function groupClips(clips: Clip[]): ClipGroup[] {
  const by = new Map<string, ClipGroup>();
  for (const c of [...clips].sort((a, b) => a.t - b.t || a.part - b.part)) {
    const cid = cidOf(c.file);
    const g = by.get(cid);
    if (g) {
      g.clips.push(c);
      g.to = Math.max(g.to, c.t + 5);
      if (!WHY_VI[g.why] && WHY_VI[c.why]) g.why = c.why;
    } else {
      by.set(cid, { cid, why: c.why, from: c.t, to: c.t + 5, clips: [c] });
    }
  }
  return [...by.values()].sort((a, b) => a.from - b.from);
}

/**
 * Phát các phần của một đoạn vi phạm nối tiếp nhau.
 *
 * Mỗi phần là một file WebM riêng (xem `monitor/videoclip.ts` giải thích vì sao không ghép thành một file),
 * nên trình phát tự chuyển sang phần kế tiếp khi hết. **Đoạn video không làm mờ mặt** — mỗi lần mở đều được
 * ghi vào nhật ký ở server.
 */
export function ClipPlayer({ attemptId, group }: { attemptId: number; group: ClipGroup }) {
  const [urls, setUrls] = useState<string[]>([]);
  const [i, setI] = useState(0);
  const [err, setErr] = useState("");
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    if (!open) return;
    let alive = true;
    const made: string[] = [];
    Promise.all(group.clips.map((c) =>
      apiBlob(`/api/proctor/attempts/${attemptId}/clips/${encodeURIComponent(c.file)}`)
        .then((b) => { const u = URL.createObjectURL(b); made.push(u); return u; })
        .catch(() => "")))
      .then((u) => {
        if (!alive) return;
        const ok = u.filter(Boolean);
        setUrls(ok);
        if (!ok.length) setErr("Không tải được đoạn video (có thể đã quá hạn lưu).");
      });
    return () => { alive = false; made.forEach((u) => URL.revokeObjectURL(u)); };
  }, [open, attemptId, group]);

  const kb = Math.round(group.clips.reduce((s, c) => s + (c.bytes || 0), 0) / 1024);
  return (
    <div className="clip">
      <div>
        <b>{whyLabel(group.why)}</b>
        <span className="muted"> · {fmtSec(group.from)} – {fmtSec(group.to)} · {group.clips.length} phần · {kb} KB</span>
      </div>
      {!open && <button className="secondary sm" style={{ marginTop: 8 }} onClick={() => setOpen(true)}>
        <Icon name="play" size={14} />Xem video (có ghi nhật ký)</button>}
      {open && !!urls.length && (
        <>
          <video ref={ref} src={urls[i]} controls autoPlay muted playsInline
            onEnded={() => setI((k) => (k + 1 < urls.length ? k + 1 : k))} />
          <div className="cluster muted">Phần {i + 1}/{urls.length}
            {urls.map((_, k) => (
              <button key={k} className="secondary sm" disabled={k === i} onClick={() => setI(k)}>{k + 1}</button>
            ))}
          </div>
        </>
      )}
      {err && <div className="muted">{err}</div>}
    </div>
  );
}

/** Danh sách video vi phạm của một phiên. */
export function ClipList({ attemptId, clips }: { attemptId: number; clips: Clip[] }) {
  const groups = useMemo(() => groupClips(clips), [clips]);  // giữ nguyên tham chiếu để trình phát không tải lại
  return <>{groups.map((g) => <ClipPlayer key={g.cid} attemptId={attemptId} group={g} />)}</>;
}
