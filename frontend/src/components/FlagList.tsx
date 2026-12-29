/** Danh sách cờ của một phiên: lý do, trình xem bằng chứng, ghi chú và nút xác nhận / bác cờ. */
import { useState } from "react";
import { api, fmtSec } from "../api";
import ClipPlayer from "./ClipPlayer";
import DownloadZip from "./DownloadZip";
import EvidencePlayer from "./EvidencePlayer";
import Icon from "./Icon";
import { Badge, Card, Empty, Err, STATUS_VI, useAction } from "./ui";

/** Nút mở bằng chứng: clip / ảnh chỉ tải (và chỉ ghi nhật ký xem) khi giám thị chủ động bấm. */
function Evidence({ flagId, frames, clips, startT }: { flagId: number; frames: number; clips: number; startT: number }) {
  const [show, setShow] = useState<"clips" | "frames" | null>(null);
  if (!frames && !clips) return <span className="muted">Không giữ bằng chứng.</span>;
  return (
    <>
      <div className="cluster">
        {clips > 0 && <button className={show === "clips" ? "sm" : "secondary sm"} onClick={() => setShow(show === "clips" ? null : "clips")}>
          <Icon name="play" size={14} />Xem clip có tiếng ({clips} đoạn)</button>}
        {frames > 0 && <button className={show === "frames" ? "sm" : "secondary sm"} onClick={() => setShow(show === "frames" ? null : "frames")}>
          <Icon name="camera" size={14} />Xem chuỗi ảnh ({frames} khung, có hộp phát hiện)</button>}
        <DownloadZip path={`/api/proctor/flags/${flagId}/evidence.zip`} name={`bangchung_co${flagId}.zip`} />
      </div>
      {show && <div style={{ marginTop: 10 }}>{show === "clips" ? <ClipPlayer flagId={flagId} /> : <EvidencePlayer flagId={flagId} startT={startT} />}</div>}
    </>
  );
}

export default function FlagList({ flags, onChange }: { flags: any[]; onChange: () => void }) {
  const [notes, setNotes] = useState<Record<number, string>>({});
  const act = useAction();
  const review = (id: number, status: string) =>
    act.run(() => api("staff", `/api/proctor/flags/${id}/review`, { method: "POST", json: { status, note: notes[id] || "" } })).then((ok) => ok && onChange());
  const open = flags.filter((f) => f.status === "open").length;
  return (
    <Card title="Cờ" subtitle={flags.length ? `${flags.length} cờ · ${open} đang chờ xử lý` : undefined}>
      {!flags.length && <Empty icon="flag" title="Không có cờ" />}
      {flags.map((f) => (
        <div key={f.id} className={`flag-item ${f.status}`}>
          <div className="cluster" style={{ justifyContent: "space-between" }}>
            <div><b className="num">{fmtSec(f.start_t)} – {fmtSec(f.end_t)}</b> <span className="muted">· điểm {Math.round(f.score)}</span></div>
            <Badge tone={f.status === "confirmed" ? "bad" : f.status === "dismissed" ? undefined : "warn"} dot>{STATUS_VI[f.status]}</Badge>
          </div>
          <ul>{f.reasons.map(([label, n]: [string, number]) => <li key={label}>{label} <span className="muted">×{n}</span></li>)}</ul>
          <Evidence flagId={f.id} frames={f.evidence.length} clips={f.clips?.length ?? 0} startT={f.start_t} />
          <div className="row" style={{ marginTop: 12 }}>
            <input placeholder="Ghi chú của giám thị" aria-label="Ghi chú của giám thị" value={notes[f.id] ?? f.note ?? ""}
              onChange={(e) => setNotes({ ...notes, [f.id]: e.target.value })} />
            <button className="danger shrink" disabled={act.busy} onClick={() => review(f.id, "confirmed")}>Xác nhận gian lận</button>
            <button className="secondary shrink" disabled={act.busy} onClick={() => review(f.id, "dismissed")}>Bác cờ</button>
          </div>
        </div>
      ))}
      <Err msg={act.error} />
    </Card>
  );
}

