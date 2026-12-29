/** Hồ sơ bằng chứng — cấp 1: các kỳ thi (mới nhất trước), mỗi kỳ thi kèm số thí sinh, số cờ, số khung bằng chứng. */
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, fmtTime } from "../../../api";
import { StaffLayout } from "../../../components/Layout";
import { Card, Empty, Err, fold, SearchBox, StatusBadge, useLoad } from "../../../components/ui";

export type EvidenceExam = {
  id: number; code: string; title: string; status: string; created_at: number;
  attempts: number; flags: number; flagged_attempts: number; evidence_frames: number; evidence_clips: number;
};

export default function EvidenceExams() {
  const { data, error, loading } = useLoad(() => api<EvidenceExam[]>("staff", "/api/proctor/evidence/exams"));
  const [q, setQ] = useState("");
  const exams = useMemo(() => (data || []).filter((e) => !q || fold(`${e.code} ${e.title}`).includes(fold(q))), [data, q]);
  return (
    <StaffLayout title="Hồ sơ bằng chứng"
      subtitle="Hành vi gian lận được ghi lại trong từng kỳ thi. Chọn kỳ thi → thí sinh → xem lại các lần bị gắn cờ, khung bằng chứng và sự kiện.">
      <Err msg={error} />
      <Card>
        <div className="toolbar"><div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Tìm kỳ thi theo mã hoặc tên…" /></div></div>
        {loading && !data ? <p className="muted">Đang tải…</p> : !exams.length ? (
          <Empty icon="camera" title={data?.length ? "Không có kỳ thi khớp" : "Chưa có kỳ thi nào được mở"}>
            Kỳ thi ở trạng thái nháp chưa có dữ liệu nên không hiện ở đây.</Empty>
        ) : (
          <div className="exam-cards">
            {exams.map((e) => (
              <Link key={e.id} to={`/proctor/evidence/${e.id}`} className="exam-card">
                <div className="head">
                  <div><b>{e.title}</b><div className="muted">{e.code} · tạo {fmtTime(e.created_at)}</div></div>
                  <StatusBadge status={e.status} />
                </div>
                <div className="mini-stats">
                  <div><b>{e.attempts}</b><span>thí sinh</span></div>
                  <div><b className={e.flagged_attempts ? "hot" : ""}>{e.flagged_attempts}</b><span>bị gắn cờ</span></div>
                  <div><b>{e.flags}</b><span>cờ</span></div>
                  <div><b>{e.evidence_clips}</b><span>đoạn clip</span></div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </Card>
    </StaffLayout>
  );
}
