import { useState } from "react";
import { api } from "../../api";
import { ExamSelect, useExamPick } from "../../components/ExamPicker";
import Icon from "../../components/Icon";
import { StaffLayout } from "../../components/Layout";
import { Alert, Card, Err, StatCard, useAction } from "../../components/ui";

const who = (i: any) => `${i.candidate_code} (${i.full_name})`;

export default function Collusion() {
  const [examId, pick, exams] = useExamPick();
  const [res, setRes] = useState<any>(null);
  const act = useAction();
  const run = () => act.run(async () => setRes(await api("staff", `/api/analysis/exams/${examId}/collusion`, { method: "POST" })));
  return (
    <StaffLayout title="Phân tích thông đồng" subtitle="Chạy sau ca thi. Kết quả là gợi ý cho hội đồng, không phải kết luận."
      actions={<><ExamSelect id={examId} pick={pick} exams={exams} />
        <button onClick={run} disabled={!examId || act.busy}><Icon name="play" size={15} />{act.busy ? "Đang chạy…" : "Chạy phân tích"}</button></>}>
      <Alert tone="info">Đáp án được quy về đề gốc. Chỉ số ω so số câu trả lời trùng với kỳ vọng nếu làm độc lập (tính theo năng lực và độ khó),
        ngưỡng hiệu chỉnh theo số cặp, kèm độ đồng bộ thời gian trả lời.</Alert>
      <Err msg={act.error} />
      {res && (
        <>
          <div className="stats">
            <StatCard icon="users" label="Phiên" value={res.stats.attempts} />
            <StatCard icon="link" label="Cặp được xét" value={`${res.stats.candidate_pairs} / ${res.stats.all_pairs}`} small
              hint={res.stats.mode === "all_pairs" ? "mọi cặp" : "lọc trước bằng đáp án sai hiếm"} />
            <StatCard icon="chart" label="Ngưỡng z" value={res.stats.z_threshold} />
            <StatCard icon="alert" tone={res.stats.flagged_pairs ? "bad" : "ok"} label="Cặp vượt ngưỡng" value={res.stats.flagged_pairs} />
          </div>
          {res.groups.length > 0 && (
            <Card title="Nhóm nghi vấn">
              {res.groups.map((g: any, i: number) => (
                <Alert key={i} tone="warn"><b>Nhóm {i + 1}</b> (z tối đa {g.max_z}): {g.members_info.map(who).join(", ")}</Alert>
              ))}
            </Card>
          )}
          <Card title="Các cặp đáng chú ý" subtitle="50 cặp có z cao nhất; dòng đậm là cặp vượt ngưỡng.">
            <div className="table-wrap"><table>
              <thead><tr><th>Cặp</th><th>z (ω)</th><th>Trùng / kỳ vọng</th><th>Sai trùng / cùng sai</th><th>Trả lời cách &lt; 30 s</th><th>DTW</th></tr></thead>
              <tbody>{res.pairs.slice(0, 50).map((p: any) => (
                <tr key={p.a + "-" + p.b} style={{ fontWeight: p.z >= res.stats.z_threshold ? 700 : 400 }}>
                  <td>{who(p.a_info)}<span className="sub">{who(p.b_info)}</span></td><td className="num">{p.z}</td>
                  <td className="num">{p.matches} / {p.expected}</td><td className="num">{p.identical_wrong} / {p.both_wrong}</td>
                  <td className="num">{p.within_30s !== undefined ? `${Math.round(p.within_30s * 100)}%` : "–"}</td><td className="num">{p.dtw ?? "–"}</td>
                </tr>
              ))}</tbody>
            </table></div>
          </Card>
        </>
      )}
    </StaffLayout>
  );
}
