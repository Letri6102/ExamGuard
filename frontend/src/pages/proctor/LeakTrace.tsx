import { useState } from "react";
import { api } from "../../api";
import { ExamSelect, useExamPick } from "../../components/ExamPicker";
import Icon from "../../components/Icon";
import { StaffLayout } from "../../components/Layout";
import { Alert, Card, Empty, Err, useAction } from "../../components/ui";

export default function LeakTrace() {
  const [examId, pick, exams] = useExamPick();
  const [text, setText] = useState("");
  const [res, setRes] = useState<any>(null);
  const act = useAction();
  const run = () => act.run(async () => setRes(await api("staff", `/api/analysis/exams/${examId}/leak-trace`, { method: "POST", json: { text } })));
  return (
    <StaffLayout adminOnly title="Truy vết đề bị lộ" subtitle="Tìm thí sinh nguồn của một đề bị lộ bằng watermark và dấu vân tay nội dung."
      actions={<ExamSelect id={examId} pick={pick} exams={exams} />}>
      <Card title="Nội dung bị lộ" subtitle="Dán chữ chép tay hoặc chữ đọc được từ ảnh chụp (OCR). Hệ thống so thứ tự câu, thứ tự phương án, giá trị tham số và cách diễn đạt với đề riêng của từng thí sinh.">
        <textarea id="leak" aria-label="Nội dung bị lộ" rows={9} value={text} onChange={(e) => setText(e.target.value)} placeholder="Dán nội dung đề bị lộ vào đây…" />
        <div className="cluster" style={{ marginTop: 12 }}>
          <button onClick={run} disabled={!examId || text.length < 10 || act.busy}><Icon name="search" size={16} />{act.busy ? "Đang truy vết…" : "Truy vết"}</button>
          <span className="muted">Cần ít nhất 10 ký tự.</span>
        </div>
        <Err msg={act.error} />
      </Card>
      {res && (
        <Card title="Kết quả">
          <p>Mã watermark tìm thấy: <b>{res.watermarks_found.join(", ") || "không có"}</b></p>
          {res.watermark_matches.map((m: any) => (
            <Alert key={m.attempt_id} tone="bad">Watermark khớp: <b>{m.candidate_code}</b> ({m.full_name}) · {m.pseudonym}</Alert>
          ))}
          <h3>Xếp hạng theo nội dung</h3>
          {!res.content_ranking.length ? <Empty icon="fileSearch" title="Không khớp đề nào" /> : (
            <div className="table-wrap"><table>
              <thead><tr><th>Thí sinh</th><th>Điểm</th><th>Số câu khớp</th><th>Thành phần</th></tr></thead>
              <tbody>{res.content_ranking.map((r: any) => (
                <tr key={r.attempt_id}><td><b>{r.candidate_code}</b><span className="sub">{r.full_name}</span></td><td className="num">{r.score}</td>
                  <td className="num">{r.matched_questions}</td>
                  <td className="muted">{Object.entries(r.components).map(([k, v]) => `${k}: ${v}`).join(" · ")}</td></tr>
              ))}</tbody>
            </table></div>
          )}
        </Card>
      )}
    </StaffLayout>
  );
}
