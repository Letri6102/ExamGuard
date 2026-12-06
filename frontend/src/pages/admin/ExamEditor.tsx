/** Phần "Sửa" một kỳ thi: trạng thái, tính năng AI, đề, danh sách thí sinh — mỗi phần một tab. */
import { useMemo, useState } from "react";
import { api, downloadFile } from "../../api";
import { AiFeatureSwitches, type AiFeatureInfo, type AiFeatureValues } from "../../components/AiFeatures";
import Icon from "../../components/Icon";
import { Badge, Card, Empty, Err, fold, Ok, SearchBox, StatusBadge, STATUS_VI, Tabs, useAction, useLoad } from "../../components/ui";
import type { AdminExam, Question, Registration } from "../../types";

type Tab = "overview" | "ai" | "questions" | "candidates";
const STATUSES = ["draft", "open", "closed"] as const;
const TYPE_VI: Record<Question["type"], string> = { single: "Một đáp án", multi: "Nhiều đáp án", numeric: "Số", essay: "Tự luận" };

function Overview({ exam, onChange }: { exam: AdminExam; onChange: () => void }) {
  const act = useAction();
  const setStatus = (status: string) =>
    act.run(() => api("staff", `/api/admin/exams/${exam.id}/status`, { method: "POST", json: { status } }), `Đã chuyển sang "${STATUS_VI[status]}".`)
      .then((ok) => ok && onChange());
  const facts: [string, string][] = [
    ["Thời gian", `${exam.duration_minutes} phút`],
    ["Giới hạn mỗi câu", exam.per_question_seconds ? `${exam.per_question_seconds} giây` : "Không"],
    ["Hoán vị câu / đáp án", `${exam.shuffle_questions ? "Có" : "Không"} / ${exam.shuffle_options ? "Có" : "Không"}`],
    ["Cách diễn đạt khác", exam.use_variants ? "Có" : "Không"],
    ["Quay lại câu trước", exam.allow_back ? "Cho phép" : "Không"],
    ["Xác thực FaceReg", exam.require_facereg ? "Bắt buộc" : "Không bắt buộc"],
  ];
  return (
    <>
      <div className="section-title">Trạng thái</div>
      <div className="segmented" role="group" aria-label="Trạng thái kỳ thi">
        {STATUSES.map((s) => (
          <button key={s} className={exam.status === s ? "active" : ""} disabled={act.busy} onClick={() => exam.status !== s && setStatus(s)}>{STATUS_VI[s]}</button>
        ))}
      </div>
      <p className="muted">Chỉ mở được khi kỳ thi đã có câu hỏi. Đóng kỳ thi để chạy phân tích thông đồng sau ca.</p>
      <Ok msg={act.message} /><Err msg={act.error} />
      <h3>Cấu hình</h3>
      <div className="table-wrap"><table><tbody>
        {facts.map(([k, v]) => <tr key={k}><td className="muted" style={{ width: 220 }}>{k}</td><td>{v}</td></tr>)}
      </tbody></table></div>
    </>
  );
}

function AiTab({ exam, catalog, onChange }: { exam: AdminExam; catalog: AiFeatureInfo[] | null; onChange: () => void }) {
  const [ai, setAi] = useState<AiFeatureValues>(exam.ai_features || {});
  const toggle = async (key: string, on: boolean) => {
    const r = await api<AdminExam>("staff", `/api/admin/exams/${exam.id}/ai-features`, { method: "PUT", json: { [key]: on } });
    setAi(r.ai_features);
    onChange();
  };
  if (!catalog) return null;
  return <AiFeatureSwitches catalog={catalog} values={ai} onToggle={toggle}
    note="Lưu ngay khi bật/tắt. Server áp dụng tức thì; máy thí sinh áp dụng khi bắt đầu hoặc tải lại trang làm bài." />;
}

function QuestionsTab({ exam, questions, onChange }: { exam: AdminExam; questions: Question[]; onChange: () => void }) {
  const [sel, setSel] = useState<number[]>(exam.question_ids);
  const [q, setQ] = useState("");
  const act = useAction();
  const shown = useMemo(() => {
    const needle = fold(q.trim());
    return questions.filter((x) => !needle || fold(`${x.id} ${x.bank} ${x.stem}`).includes(needle));
  }, [questions, q]);
  const save = () => act.run(() => api("staff", `/api/admin/exams/${exam.id}/questions`, { method: "PUT", json: { question_ids: sel } }), "Đã lưu đề.")
    .then((ok) => ok && onChange());
  const dirty = sel.join(",") !== exam.question_ids.join(",");
  return (
    <>
      <div className="toolbar">
        <div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Tìm câu hỏi theo nội dung, ngân hàng, số thứ tự…" /></div>
        <Badge tone="info">Đã chọn {sel.length}</Badge>
        <button onClick={save} disabled={act.busy || !dirty}>Lưu đề</button>
      </div>
      {!questions.length ? <Empty icon="book" title="Ngân hàng câu hỏi trống">Thêm câu hỏi ở tab "Ngân hàng câu hỏi".</Empty> : (
        <div className="list-select">
          {shown.map((x) => (
            <label key={x.id}>
              <input type="checkbox" checked={sel.includes(x.id)} onChange={(e) => setSel(e.target.checked ? [...sel, x.id] : sel.filter((v) => v !== x.id))} />
              <span><b>#{x.id}</b> {x.stem.slice(0, 140)}<span className="sub">{TYPE_VI[x.type]}{x.bank ? ` · ${x.bank}` : ""}</span></span>
            </label>
          ))}
        </div>
      )}
      <Ok msg={act.message} /><Err msg={act.error} />
    </>
  );
}

function CandidatesTab({ exam, onChange }: { exam: AdminExam; onChange: () => void }) {
  const roster = useLoad(() => api<Registration[]>("staff", `/api/admin/exams/${exam.id}/candidates`), [exam.id]);
  const [q, setQ] = useState("");
  const act = useAction();
  const importCsv = (file?: File) => file && act.run(async () => {
    const fd = new FormData();
    fd.append("file", file);
    const r = await api("staff", `/api/admin/exams/${exam.id}/candidates/import`, { method: "POST", body: fd });
    act.setMessage(`Đã thêm ${r.added}, cập nhật ${r.updated} thí sinh.`);
    roster.reload();
    onChange();
  });
  const rows = (roster.data || []).filter((r) => !q || fold(`${r.code} ${r.full_name}`).includes(fold(q)));
  return (
    <>
      <div className="toolbar">
        <div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Tìm theo số báo danh hoặc họ tên…" /></div>
        <label className="shrink" style={{ margin: 0 }}>
          <span className="sr-only">Nhập danh sách CSV</span>
          <input type="file" accept=".csv" onChange={(e) => importCsv(e.target.files?.[0])} style={{ maxWidth: 260 }} />
        </label>
        <button className="secondary" onClick={() => act.run(() => downloadFile(`/api/admin/exams/${exam.id}/candidates.csv`, `${exam.code}_thi_sinh.csv`))}>
          <Icon name="download" size={16} />Tải danh sách + mã dự thi</button>
      </div>
      <p className="muted" style={{ marginTop: 0 }}>CSV gồm các cột <code>code,full_name[,email][,shift]</code> — mã thí sinh trùng số báo danh bên FaceReg.</p>
      <Ok msg={act.message} /><Err msg={act.error || roster.error} />
      {!rows.length ? <Empty icon="users" title={roster.data?.length ? "Không có thí sinh khớp" : "Chưa có thí sinh"} /> : (
        <div className="table-wrap scroll"><table>
          <thead><tr><th>SBD</th><th>Họ tên</th><th>Mã dự thi</th><th>Trạng thái</th><th>Điểm</th></tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.registration_id}><td><b>{r.code}</b></td><td>{r.full_name}</td><td><code>{r.access_code}</code></td>
              <td>{r.attempt ? <StatusBadge status={r.attempt.status} /> : <span className="muted">Chưa vào thi</span>}</td>
              <td className="num">{r.attempt?.score ?? "–"}</td></tr>
          ))}</tbody>
        </table></div>
      )}
    </>
  );
}

export default function ExamEditor({ exam, questions, catalog, onChange, onClose }: {
  exam: AdminExam; questions: Question[]; catalog: AiFeatureInfo[] | null; onChange: () => void; onClose: () => void;
}) {
  const [tab, setTab] = useState<Tab>("overview");
  const tabs: { key: Tab; label: string; icon: "settings" | "cpu" | "book" | "users"; count?: number }[] = [
    { key: "overview", label: "Tổng quan", icon: "settings" },
    { key: "ai", label: "Tính năng AI", icon: "cpu" },
    { key: "questions", label: "Câu hỏi", icon: "book", count: exam.question_ids.length },
    { key: "candidates", label: "Thí sinh", icon: "users", count: exam.registrations },
  ];
  return (
    <Card title={exam.title} subtitle={`Mã ${exam.code}`}
      actions={<><StatusBadge status={exam.status} /><button className="ghost" onClick={onClose} aria-label="Đóng"><Icon name="x" size={16} /></button></>}>
      <Tabs tabs={tabs} active={tab} onChange={setTab} />
      {tab === "overview" && <Overview exam={exam} onChange={onChange} />}
      {tab === "ai" && <AiTab exam={exam} catalog={catalog} onChange={onChange} />}
      {tab === "questions" && <QuestionsTab exam={exam} questions={questions} onChange={onChange} />}
      {tab === "candidates" && <CandidatesTab exam={exam} onChange={onChange} />}
    </Card>
  );
}
