import { useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtSec } from "../../api";
import { type Clip, ClipPlayer, groupClips, whyLabel } from "../../components/ClipPlayer";
import { DownloadZip, Evidence } from "../../components/Evidence";
import { ExamSelect, useExamPick } from "../../components/ExamPicker";
import { Card, Err, RiskBar, STATUS_VI, StaffHeader, useLoad } from "../../components/ui";
import { WARNINGS, type WarningCode } from "../../monitor/warnings";

type Flag = { id: number; start_t: number; end_t: number; score: number; status: string; reasons: [string, number][];
  evidence: string[] };
type Row = { id: number; pseudonym: string; candidate_code: string; full_name: string; status: string; peak: number;
  tier: string; warnings: Record<string, number>; warning_total: number; flags: Flag[]; frames: number;
  clips: Clip[] };

/** Gộp số lần cảnh báo theo mức. Bảng mức nằm ở `monitor/warnings.ts` — chỉ có một bản, không chép sang server. */
function bySeverity(w: Record<string, number>) {
  let bad = 0;
  let warn = 0;
  for (const [code, n] of Object.entries(w)) {
    const sev = WARNINGS[code as WarningCode]?.severity;
    if (sev === "bad") bad += n;
    else warn += n;
  }
  return { bad, warn };
}

function Codes({ w }: { w: Record<string, number> }) {
  const items = Object.entries(w).sort((a, b) => b[1] - a[1]);
  if (!items.length) return <span className="muted">—</span>;
  return (
    <>
      {items.map(([code, n]) => {
        const info = WARNINGS[code as WarningCode];
        const sev = info?.severity === "bad" ? "bad" : "warn";
        return (
          <span key={code} className={`chip ${sev}`} title={info?.title || code}>
            {info?.title || code} ×{n}
          </span>
        );
      })}
    </>
  );
}

function CandidateRow({ r }: { r: Row }) {
  const [open, setOpen] = useState(false);
  const sev = bySeverity(r.warnings);
  return (
    <>
      <tr>
        <td>
          <b>{r.candidate_code}</b> · {r.full_name}
          <div className="muted">{r.pseudonym} · {STATUS_VI[r.status] || r.status} · máy {r.tier}</div>
        </td>
        <td style={{ minWidth: 120 }}><RiskBar value={r.peak} /></td>
        <td className="num">{sev.bad ? <b className="sev-bad">{sev.bad}</b> : "0"}</td>
        <td className="num">{sev.warn || "0"}</td>
        <td className="num">{r.flags.length}</td>
        <td className="num">{r.frames}</td>
        <td className="num">{groupClips(r.clips || []).length || "0"}</td>
        <td>
          <button className="secondary" onClick={() => setOpen(!open)} disabled={!r.frames && !r.flags.length}>
            {open ? "Đóng" : "Bằng chứng"}
          </button>{" "}
          {!!r.frames && <DownloadZip path={`/api/proctor/attempts/${r.id}/evidence.zip`}
            name={`bangchung_${r.candidate_code}.zip`} label="Tải .zip" />}{" "}
          <Link to={`/proctor/attempt/${r.id}`}>Chi tiết</Link>
        </td>
      </tr>
      <tr>
        <td colSpan={8} style={{ paddingTop: 0 }}>
          <Codes w={r.warnings} />
          {open && (
            <div style={{ marginTop: 8 }}>
              {!!(r.clips || []).length && (
                <div className="card" style={{ marginBottom: 8 }}>
                  <h4>Video đoạn vi phạm</h4>
                  <p className="muted">
                    Mỗi đoạn khoảng ±10 giây quanh thời điểm bị phát hiện, do máy thí sinh ghi và gửi lên khi có
                    sự kiện. <b>Video không làm mờ khuôn mặt</b> để giám thị đối chiếu đúng người và đúng hành vi;
                    mỗi lần mở đều được ghi vào nhật ký.
                  </p>
                  {groupClips(r.clips).map((g) => <ClipPlayer key={g.cid} attemptId={r.id} group={g} />)}
                </div>
              )}
              {r.flags.length === 0 && <div className="muted">Phiên này không có cờ nào.</div>}
              {r.flags.map((f) => (
                <div key={f.id} className="card" style={{ marginBottom: 8 }}>
                  <div>
                    <b>{fmtSec(f.start_t)} – {fmtSec(f.end_t)}</b> · điểm {Math.round(f.score)}
                    {f.status !== "open" && <> · đã duyệt: {f.status === "confirmed" ? "xác nhận" : "bỏ qua"}</>}
                  </div>
                  <div className="muted">{f.reasons.map(([label, n]) => `${label} (${n})`).join(" · ") || "—"}</div>
                  {(() => {
                    // đoạn video rơi vào khoảng thời gian của cờ này -> nói thẳng vi phạm nào
                    const inside = groupClips(r.clips || []).filter((g) => g.to >= f.start_t - 5 && g.from <= f.end_t + 5);
                    if (!inside.length) return null;
                    return <div className="muted">Video: {inside.map((g) => whyLabel(g.why)).join(" · ")}</div>;
                  })()}
                  <Evidence flagId={f.id} names={f.evidence} startT={f.start_t} />
                </div>
              ))}
            </div>
          )}
        </td>
      </tr>
    </>
  );
}

export default function EvidenceArchive() {
  const [examId, pick, exams] = useExamPick();
  const { data, error } = useLoad<Row[]>(
    () => (examId ? api("staff", `/api/proctor/exams/${examId}/evidence`) : Promise.resolve([])), [examId]);
  const rows = (data || []).slice().sort((a, b) => {
    const sa = bySeverity(a.warnings);
    const sb = bySeverity(b.warnings);
    return sb.bad - sa.bad || sb.warn - sa.warn || b.frames - a.frames || b.peak - a.peak;
  });
  const withSomething = rows.filter((r) => r.warning_total || r.flags.length);
  return (
    <>
      <StaffHeader />
      <main>
        <Card title="Kho bằng chứng theo kỳ thi">
          <ExamSelect id={examId} pick={pick} exams={exams} />
          <Err msg={error} />
          <p className="muted">
            Xếp theo số lần cảnh báo mức nặng, rồi mức nhắc nhở. Bằng chứng là <b>khung ảnh</b> 320 px đã pixel hóa
            khuôn mặt ngay trên máy thí sinh (1 khung/giây, khoảng ±10 giây quanh sự kiện) — không có video và
            không có âm thanh. Mỗi lần mở đều được ghi vào nhật ký.
          </p>
          {!!examId && !!withSomething.length && (
            <p>
              <DownloadZip path={`/api/proctor/exams/${examId}/evidence.zip`} name="bangchung_ky_thi.zip"
                label="Tải cả kỳ thi (.zip)" />
              <span className="muted"> — gói gồm manifest.json và ghi chú cách đọc; tối đa 400 MB một lần.</span>
            </p>
          )}
          {data && !withSomething.length && <div className="alert">Kỳ thi này chưa có cảnh báo hay cờ nào.</div>}
          {!!withSomething.length && (
            <table>
              <thead>
                <tr>
                  <th>Thí sinh</th><th>Rủi ro cao nhất</th><th className="num">Nặng</th><th className="num">Nhắc</th>
                  <th className="num">Cờ</th><th className="num">Khung</th><th className="num">Video</th><th />
                </tr>
              </thead>
              <tbody>{withSomething.map((r) => <CandidateRow key={r.id} r={r} />)}</tbody>
            </table>
          )}
          {rows.length > withSomething.length && (
            <p className="muted">{rows.length - withSomething.length} thí sinh khác không có cảnh báo nào.</p>
          )}
        </Card>
      </main>
    </>
  );
}
