/** Hồ sơ bằng chứng — cấp 3: mọi hành vi gian lận được ghi lại của một thí sinh (cờ + khung bằng chứng, sự kiện, danh tính). */
import { Link, useParams } from "react-router-dom";
import { api, fmtSec } from "../../../api";
import DownloadZip from "../../../components/DownloadZip";
import { eventDetail, EV_VI, RECORDED_EVENTS } from "../../../components/eventLabels";
import FlagList from "../../../components/FlagList";
import Icon from "../../../components/Icon";
import { StaffLayout } from "../../../components/Layout";
import { Badge, Breadcrumbs, Card, Empty, Err, StatCard, StatusBadge, useLoad } from "../../../components/ui";

export default function EvidenceCandidate() {
  const { examId, attemptId } = useParams();
  const { data: d, error, reload, loading } = useLoad(() => api("staff", `/api/proctor/attempts/${attemptId}`), [attemptId]);
  const exam = useLoad(() => api<{ exam: { code: string } }>("staff", `/api/proctor/evidence/exams/${examId}`), [examId]);
  const events = (d?.events || []).filter((e: any) => RECORDED_EVENTS.includes(e.kind));
  const mismatches = (d?.identity || []).filter((i: any) => i.status === "MISMATCH");
  const frames = (d?.flags || []).reduce((a: number, f: any) => a + f.evidence.length, 0);
  const clipCount = (d?.flags || []).reduce((a: number, f: any) => a + (f.clips?.length ?? 0), 0);
  const counts: Record<string, number> = {};
  for (const e of events) counts[e.kind] = (counts[e.kind] || 0) + 1;

  return (
    <StaffLayout title={d ? d.candidate.full_name : "Thí sinh"}
      subtitle={<Breadcrumbs items={[
        { label: "Hồ sơ bằng chứng", to: "/proctor/evidence" },
        { label: exam.data?.exam.code ?? "Kỳ thi", to: `/proctor/evidence/${examId}` },
        { label: d ? `${d.candidate.code} · ${d.attempt.pseudonym}` : "…" },
      ]} />}
      actions={d && <>
        <StatusBadge status={d.attempt.status} />
        {frames + clipCount > 0 && <DownloadZip path={`/api/proctor/attempts/${attemptId}/evidence.zip`}
          name={`bangchung_${d.candidate.code}.zip`} label="Tải bằng chứng (.zip)" />}
        <Link to={`/proctor/attempt/${attemptId}`}><button className="secondary"><Icon name="chart" size={16} />Đồ thị rủi ro & chi tiết phiên</button></Link>
      </>}>
      <Err msg={error} />
      {loading && !d && <p className="muted">Đang tải…</p>}
      {d && (
        <>
          <div className="stats">
            <StatCard icon="flag" tone={d.flags.length ? "warn" : "ok"} label="Lần bị gắn cờ" value={d.flags.length}
              hint={`${d.flags.filter((f: any) => f.status === "open").length} chưa xử lý`} />
            <StatCard icon="camera" label="Bằng chứng" value={`${frames} ảnh · ${clipCount} clip`} small />
            <StatCard icon="monitor" tone={events.length ? "warn" : "ok"} label="Hành vi trình duyệt" value={events.length} />
            <StatCard icon="user" tone={mismatches.length ? "bad" : "ok"} label="Mặt không khớp" value={mismatches.length} />
          </div>

          <FlagList flags={d.flags} onChange={reload} />

          <Card title="Hành vi trình duyệt bị ghi nhận" subtitle="Rời tab, mất tiêu điểm, thoát toàn màn hình, dán/sao chép bị chặn, chụp màn hình, cảnh báo đã gửi.">
            {!events.length ? <Empty icon="monitor" title="Không có hành vi trình duyệt nào bị ghi nhận" /> : (
              <>
                <div className="reason-chips" style={{ marginBottom: 12 }}>
                  {Object.entries(counts).map(([k, n]) => <span key={k} className="ev">{EV_VI[k] || k} ×{n}</span>)}
                </div>
                <div className="table-wrap scroll"><table>
                  <thead><tr><th>Thời điểm</th><th>Hành vi</th><th>Chi tiết</th></tr></thead>
                  <tbody>{events.map((e: any, k: number) => (
                    <tr key={k}><td className="num">{fmtSec(e.t)}</td><td>{EV_VI[e.kind] || e.kind}</td><td className="muted">{eventDetail(e.kind, e.detail)}</td></tr>
                  ))}</tbody>
                </table></div>
              </>
            )}
          </Card>

          <Card title="Xác thực khuôn mặt không khớp" subtitle="Các lần FaceReg so khuôn mặt trong giờ thi với ảnh đăng ký và báo không phải cùng người.">
            {!mismatches.length ? <Empty icon="user" title="Không có lần nào không khớp" /> : (
              <div className="table-wrap"><table>
                <thead><tr><th>Thời điểm</th><th>Kết quả</th><th>Điểm</th><th>Lý do kiểm tra</th></tr></thead>
                <tbody>{mismatches.map((i: any, k: number) => (
                  <tr key={k}><td className="num">{fmtSec(i.t)}</td><td><Badge tone="bad">{i.status}</Badge></td>
                    <td className="num">{i.score?.toFixed?.(3) ?? "–"}</td><td>{i.reason === "reappear" ? "mặt xuất hiện lại" : "định kỳ"}</td></tr>
                ))}</tbody>
              </table></div>
            )}
          </Card>
        </>
      )}
    </StaffLayout>
  );
}
