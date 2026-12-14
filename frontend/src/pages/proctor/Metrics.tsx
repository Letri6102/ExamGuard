import { api, downloadFile } from "../../api";
import { ExamSelect, useExamPick } from "../../components/ExamPicker";
import Icon from "../../components/Icon";
import { StaffLayout } from "../../components/Layout";
import { Card, Err, StatCard, useAction, useLoad } from "../../components/ui";

const pct = (x: number | null | undefined) => (x === null || x === undefined ? "–" : `${Math.round(x * 1000) / 10}%`);

export default function Metrics() {
  const [examId, pick, exams] = useExamPick();
  const m = useLoad(() => (examId ? api("staff", `/api/proctor/exams/${examId}/metrics`) : Promise.resolve(null)), [examId]);
  const sys = useLoad(() => api("staff", "/api/analysis/system"));
  const exp = useAction();
  const d = m.data;
  const s = sys.data;
  return (
    <StaffLayout title="Thống kê đánh giá" subtitle="Số liệu tổng hợp của kỳ thi và tình trạng pipeline phía server."
      actions={<><ExamSelect id={examId} pick={pick} exams={exams} />
        <button className="secondary" disabled={!examId || exp.busy}
          onClick={() => exp.run(() => downloadFile(`/api/proctor/exams/${examId}/export.csv`, `features_exam${examId}.csv`))}>
          <Icon name="download" size={16} />Xuất đặc trưng + nhãn</button></>}>
      <Err msg={m.error || exp.error} />
      {d && (
        <>
          <div className="section-title">Kỳ thi</div>
          <div className="stats">
            <StatCard icon="users" label="Phiên thi" value={d.attempts} />
            <StatCard icon="flag" tone={d.flagged_attempts ? "warn" : "ok"} label="Phiên bị gắn cờ" value={d.flagged_attempts} />
            <StatCard icon="list" label="Cờ / xác nhận / bác" small
              value={`${d.flags} / ${d.flags_by_status.confirmed || 0} / ${d.flags_by_status.dismissed || 0}`} />
            <StatCard icon="checkCircle" tone="ok" label="Tỉ lệ cờ đúng" value={pct(d.flag_precision)} />
            <StatCard icon="alert" tone="warn" label="Gian lận trong mẫu không cờ" value={pct(d.unflagged_cheating_rate)} hint={`n = ${d.unflagged_sample_size}`} />
            <StatCard icon="users" label="Đồng thuận giám thị (κ)" value={d.reviewer_kappa ?? "–"} hint={`${d.kappa_pairs} phiên`} />
          </div>
          <Card title="Theo hạng máy" subtitle="Kiểm tra công bằng giữa thiết bị yếu và mạnh: tỉ lệ cờ sai không nên dồn vào một hạng.">
            <div className="table-wrap"><table>
              <thead><tr><th>Hạng</th><th>Phiên</th><th>Tỉ lệ bị gắn cờ</th><th>Cờ xác nhận</th><th>Cờ bị bác</th><th>Tỉ lệ cờ sai</th></tr></thead>
              <tbody>{Object.entries(d.by_tier).map(([t, v]: [string, any]) => (
                <tr key={t}><td><b>{t}</b></td><td className="num">{v.attempts}</td><td className="num">{pct(v.flag_rate)}</td>
                  <td className="num">{v.confirmed_flags}</td><td className="num">{v.dismissed_flags}</td><td className="num">{pct(v.false_flag_share)}</td></tr>
              ))}</tbody>
            </table></div>
          </Card>
        </>
      )}
      {s && (
        <>
          <div className="section-title">Hệ thống</div>
          <div className="stats">
            <StatCard icon="cpu" label="Chấm rủi ro" value={s.scorer === "fusion" ? "Mô hình hợp nhất" : "Luật ngưỡng"} small />
            <StatCard icon="eye" tone={s.yolo ? "ok" : "warn"} label="YOLO" value={s.yolo ? "Đang bật" : "Chưa có mô hình"} small />
            <StatCard icon="list" label="Hàng đợi" value={s.bus.kind} small />
            <StatCard icon="clock" label="Độ trễ p50 / p95" value={`${s.latency_p50 ?? "–"} / ${s.latency_p95 ?? "–"} s`} small />
            <StatCard icon="camera" label="Khung đã xử lý" value={(s.frames_processed.hi || 0) + (s.frames_processed.lo || 0)} />
            <StatCard icon="alert" tone={s.bus.frames_dropped ? "warn" : "ok"} label="Khung bị bỏ (quá tải)" value={s.bus.frames_dropped ?? "–"} />
          </div>
        </>
      )}
    </StaffLayout>
  );
}
