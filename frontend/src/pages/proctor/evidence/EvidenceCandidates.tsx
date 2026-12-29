/** Hồ sơ bằng chứng — cấp 2: thí sinh của một kỳ thi, ai có hành vi bị ghi nhận lên đầu. */
import { useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api } from "../../../api";
import DownloadZip from "../../../components/DownloadZip";
import { EV_VI } from "../../../components/eventLabels";
import { StaffLayout } from "../../../components/Layout";
import { Badge, Breadcrumbs, Card, Empty, Err, fold, RiskBar, SearchBox, StatCard, StatusBadge, useLoad } from "../../../components/ui";

export type EvidenceCandidateRow = {
  attempt_id: number; candidate_code: string; full_name: string; pseudonym: string; status: string; peak: number;
  flags: number; flags_open: number; flags_confirmed: number; flags_dismissed: number; evidence_frames: number; evidence_clips: number;
  top_reasons: [string, number][]; events: Record<string, number>; id_mismatch: number;
};
type Resp = { exam: { id: number; code: string; title: string; status: string }; candidates: EvidenceCandidateRow[] };

const recorded = (r: EvidenceCandidateRow) => r.flags + Object.values(r.events).reduce((a, b) => a + b, 0) + r.id_mismatch;

export default function EvidenceCandidates() {
  const { examId } = useParams();
  const nav = useNavigate();
  const { data, error, loading } = useLoad(() => api<Resp>("staff", `/api/proctor/evidence/exams/${examId}`), [examId]);
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<"recorded" | "all">("recorded");
  const all = data?.candidates || [];
  const rows = useMemo(() => all
    .filter((r) => filter === "all" || recorded(r) > 0)
    .filter((r) => !q || fold(`${r.candidate_code} ${r.full_name} ${r.pseudonym}`).includes(fold(q))), [all, filter, q]);
  const sum = (k: "flags" | "flags_open" | "evidence_frames" | "evidence_clips") => all.reduce((a, r) => a + r[k], 0);

  return (
    <StaffLayout title={data ? data.exam.title : "Hồ sơ bằng chứng"}
      subtitle={<Breadcrumbs items={[{ label: "Hồ sơ bằng chứng", to: "/proctor/evidence" }, { label: data ? data.exam.code : "…" }]} />}
      actions={data && <>
        <StatusBadge status={data.exam.status} />
        {sum("evidence_frames") + sum("evidence_clips") > 0 && <DownloadZip path={`/api/proctor/exams/${examId}/evidence.zip`}
          name={`bangchung_${data.exam.code}.zip`} label="Tải cả kỳ thi (.zip, tối đa 400 MB)" />}
      </>}>
      <Err msg={error} />
      {loading && !data && <p className="muted">Đang tải…</p>}
      {data && (
        <>
          <div className="stats">
            <StatCard icon="users" label="Thí sinh" value={all.length} hint={`${all.filter((r) => recorded(r) > 0).length} người có hành vi bị ghi nhận`} />
            <StatCard icon="flag" tone={sum("flags") ? "warn" : "ok"} label="Cờ" value={sum("flags")} hint={`${sum("flags_open")} chưa xử lý`} />
            <StatCard icon="camera" label="Bằng chứng" value={`${sum("evidence_frames")} ảnh · ${sum("evidence_clips")} clip`} small
              hint="Hình rõ mặt, clip có tiếng; mỗi lần xem đều ghi nhật ký" />
          </div>
          <Card>
            <div className="toolbar">
              <div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Tìm theo tên, số báo danh, mã giả danh…" /></div>
              <div className="segmented" role="group" aria-label="Lọc thí sinh">
                <button className={filter === "recorded" ? "active" : ""} onClick={() => setFilter("recorded")}>Có ghi nhận</button>
                <button className={filter === "all" ? "active" : ""} onClick={() => setFilter("all")}>Tất cả</button>
              </div>
            </div>
            {!rows.length ? (
              <Empty icon="checkCircle" title={filter === "recorded" && !q ? "Không thí sinh nào có hành vi bị ghi nhận" : "Không có thí sinh khớp"} />
            ) : (
              <div className="table-wrap"><table>
                <thead><tr><th>Thí sinh</th><th>Bài làm</th><th>Cờ</th><th>Hành vi bị ghi nhận</th><th>Ảnh / clip</th><th style={{ minWidth: 130 }}>Rủi ro cao nhất</th></tr></thead>
                <tbody>{rows.map((r) => (
                  <tr key={r.attempt_id} className="clickable" onClick={() => nav(`/proctor/evidence/${examId}/${r.attempt_id}`)}>
                    <td><b>{r.full_name}</b><span className="sub">{r.candidate_code} · {r.pseudonym}</span></td>
                    <td><StatusBadge status={r.status} /></td>
                    <td><div className="cluster" style={{ gap: 4 }}>
                      {r.flags_open > 0 && <Badge tone="warn">{r.flags_open} chờ xử lý</Badge>}
                      {r.flags_confirmed > 0 && <Badge tone="bad">{r.flags_confirmed} xác nhận</Badge>}
                      {r.flags_dismissed > 0 && <Badge>{r.flags_dismissed} bác</Badge>}
                      {!r.flags && <span className="muted">–</span>}
                    </div></td>
                    <td><div className="reason-chips">
                      {r.top_reasons.map(([label, n]) => <span key={label}>{label} ×{n}</span>)}
                      {Object.entries(r.events).map(([k, n]) => <span key={k} className="ev">{EV_VI[k] || k} ×{n}</span>)}
                      {r.id_mismatch > 0 && <span>Mặt không khớp ×{r.id_mismatch}</span>}
                      {!recorded(r) && <span className="muted" style={{ background: "none" }}>Không có</span>}
                    </div></td>
                    <td className="num">{r.evidence_frames || r.evidence_clips ? `${r.evidence_frames} / ${r.evidence_clips}` : <span className="muted">–</span>}</td>
                    <td><RiskBar value={r.peak} /></td>
                  </tr>
                ))}</tbody>
              </table></div>
            )}
          </Card>
        </>
      )}
    </StaffLayout>
  );
}
