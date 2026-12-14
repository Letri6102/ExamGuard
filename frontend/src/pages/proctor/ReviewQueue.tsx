import { useNavigate } from "react-router-dom";
import { api, fmtSec } from "../../api";
import { ExamSelect, useExamPick } from "../../components/ExamPicker";
import { StaffLayout } from "../../components/Layout";
import { Card, Empty, Err, RiskBar, useLoad } from "../../components/ui";

export default function ReviewQueue() {
  const nav = useNavigate();
  const [examId, pick, exams] = useExamPick();
  const { data, error } = useLoad(() => (examId ? api("staff", `/api/proctor/exams/${examId}/review-queue`) : Promise.resolve(null)), [examId]);
  const flags: any[] = data?.flags || [];
  const sample: any[] = data?.sample || [];
  return (
    <StaffLayout title="Hàng đợi rà soát" subtitle="Cờ đang chờ giám thị kết luận, và mẫu ngẫu nhiên các phiên không bị gắn cờ."
      actions={<ExamSelect id={examId} pick={pick} exams={exams} />}>
      <Err msg={error} />
      <Card title="Cờ đang mở" subtitle={`${flags.length} cờ · sắp theo thứ tự hệ thống trả về`}>
        {!flags.length ? <Empty icon="checkCircle" title="Không còn cờ nào chờ xử lý" /> : (
          <div className="table-wrap"><table>
            <thead><tr><th>Thí sinh</th><th>Thời điểm</th><th>Điểm</th><th>Lý do chính</th></tr></thead>
            <tbody>{flags.map((f) => (
              <tr key={f.flag_id} className="clickable" onClick={() => nav(`/proctor/attempt/${f.attempt_id}`)}>
                <td><b>{f.candidate_code}</b><span className="sub">{f.pseudonym}</span></td>
                <td className="num">{fmtSec(f.start_t)} – {fmtSec(f.end_t)}</td>
                <td style={{ minWidth: 140 }}><RiskBar value={f.score} /></td>
                <td className="muted">{f.reasons.slice(0, 3).map((r: [string, number]) => r[0]).join(" · ")}</td>
              </tr>
            ))}</tbody>
          </table></div>
        )}
      </Card>
      <Card title="Mẫu ngẫu nhiên phiên không bị gắn cờ"
        subtitle="Rà soát các phiên này giúp ước lượng tỉ lệ gian lận bị bỏ sót (recall) mà không thiên lệch theo cờ của hệ thống.">
        {!sample.length ? <Empty icon="users" title="Chưa có phiên nào trong mẫu" /> : (
          <div className="table-wrap"><table>
            <thead><tr><th>Thí sinh</th><th>Điểm rủi ro cao nhất</th></tr></thead>
            <tbody>{sample.map((s) => (
              <tr key={s.attempt_id} className="clickable" onClick={() => nav(`/proctor/attempt/${s.attempt_id}`)}>
                <td><b>{s.candidate_code}</b><span className="sub">{s.pseudonym}</span></td>
                <td style={{ maxWidth: 240 }}><RiskBar value={s.peak} /></td>
              </tr>
            ))}</tbody>
          </table></div>
        )}
      </Card>
    </StaffLayout>
  );
}
