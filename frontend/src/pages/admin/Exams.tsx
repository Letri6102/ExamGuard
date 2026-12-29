import { useState } from "react";
import { api } from "../../api";
import { AiFeatureSwitches, defaultsOf, useAiFeatureCatalog, type AiFeatureValues } from "../../components/AiFeatures";
import Icon from "../../components/Icon";
import { Card, Empty, Err, StatusBadge, useAction, useLoad } from "../../components/ui";
import type { AdminExam, Question } from "../../types";
import ExamEditor from "./ExamEditor";

const BLANK = { code: "", title: "", duration_minutes: 60, per_question_seconds: "", shuffle_questions: true,
  shuffle_options: true, use_variants: true, allow_back: true, require_facereg: true, open_join: false };
type Form = typeof BLANK;
const OPTIONS: [keyof Form, string][] = [["shuffle_questions", "Hoán vị câu"], ["shuffle_options", "Hoán vị đáp án"],
  ["use_variants", "Dùng cách diễn đạt khác"], ["allow_back", "Cho quay lại câu trước"], ["require_facereg", "Bắt buộc xác thực FaceReg"],
  ["open_join", "Cho phép bất kỳ ai tham gia (để thử)"]];

const CODE_RE = /^[A-Za-z0-9_.-]{1,64}$/;

/** Kiểm tra giống ExamIn ở backend/app/routers/admin.py, để báo lỗi ngay dưới ô thay vì đợi server trả 422. */
function validate(f: Form): Partial<Record<keyof Form, string>> {
  const e: Partial<Record<keyof Form, string>> = {};
  if (!f.code) e.code = "Nhập mã kỳ thi.";
  else if (!CODE_RE.test(f.code)) e.code = "Chỉ dùng chữ không dấu, số và _ . - (không dấu cách), tối đa 64 ký tự. VD: CTDL_2026";
  if (!f.title.trim()) e.title = "Nhập tên kỳ thi.";
  else if (f.title.length > 256) e.title = "Tối đa 256 ký tự.";
  if (!Number.isInteger(f.duration_minutes) || f.duration_minutes < 1 || f.duration_minutes > 600) e.duration_minutes = "Từ 1 đến 600 phút.";
  const pq = Number(f.per_question_seconds);
  if (f.per_question_seconds !== "" && (!Number.isInteger(pq) || pq < 10 || pq > 3600)) e.per_question_seconds = "Từ 10 đến 3600 giây, hoặc để trống.";
  return e;
}

function CreateExam({ onCreated }: { onCreated: (id: number) => void }) {
  const catalog = useAiFeatureCatalog();
  const [f, setF] = useState<Form>(BLANK);
  const [ai, setAi] = useState<AiFeatureValues>({});
  const act = useAction();
  const [touched, setTouched] = useState<Partial<Record<keyof Form, boolean>>>({});
  const errors = validate(f);
  const invalid = Object.keys(errors).length > 0;
  const hint = (k: keyof Form) => touched[k] && errors[k] ? <div className="field-error">{errors[k]}</div> : null;
  const touch = (k: keyof Form) => () => setTouched((t) => ({ ...t, [k]: true }));
  const create = () => act.run(async () => {
    const r = await api<AdminExam>("staff", "/api/admin/exams", { method: "POST", json: {
      ...f, per_question_seconds: f.per_question_seconds ? Number(f.per_question_seconds) : null,
      ai_features: { ...defaultsOf(catalog.data || []), ...ai },
    } });
    setF(BLANK);
    setAi({});
    setTouched({});
    onCreated(r.id);
  });
  return (
    <Card title="Tạo kỳ thi mới" subtitle="Mã kỳ thi phải trùng với mã bên FaceReg nếu dùng xác thực khuôn mặt.">
      <div className="form-grid">
        <div><label htmlFor="ex-code">Mã kỳ thi</label>
          <input id="ex-code" value={f.code} placeholder="VD: CTDL_2026" aria-invalid={Boolean(touched.code && errors.code)}
            onBlur={touch("code")} onChange={(e) => setF({ ...f, code: e.target.value.trim() })} />{hint("code")}</div>
        <div><label htmlFor="ex-title">Tên kỳ thi</label>
          <input id="ex-title" value={f.title} placeholder="VD: Cấu trúc dữ liệu – Giữa kỳ" aria-invalid={Boolean(touched.title && errors.title)}
            onBlur={touch("title")} onChange={(e) => setF({ ...f, title: e.target.value })} />{hint("title")}</div>
        <div><label htmlFor="ex-dur">Thời gian (phút)</label>
          <input id="ex-dur" type="number" min={1} max={600} value={f.duration_minutes} aria-invalid={Boolean(touched.duration_minutes && errors.duration_minutes)}
            onBlur={touch("duration_minutes")} onChange={(e) => setF({ ...f, duration_minutes: Number(e.target.value) })} />{hint("duration_minutes")}</div>
        <div><label htmlFor="ex-pq">Giới hạn mỗi câu (giây)</label>
          <input id="ex-pq" type="number" min={10} max={3600} placeholder="Không giới hạn" value={f.per_question_seconds}
            aria-invalid={Boolean(touched.per_question_seconds && errors.per_question_seconds)}
            onBlur={touch("per_question_seconds")} onChange={(e) => setF({ ...f, per_question_seconds: e.target.value })} />{hint("per_question_seconds")}</div>
      </div>
      <h3>Tùy chọn đề thi</h3>
      <div className="cluster" style={{ gap: 18 }}>
        {OPTIONS.map(([k, label]) => (
          <label key={k} className="check"><input type="checkbox" checked={Boolean(f[k])} onChange={(e) => setF({ ...f, [k]: e.target.checked })} />{label}</label>
        ))}
      </div>
      <h3>Tính năng AI giám sát</h3>
      {catalog.data && <AiFeatureSwitches catalog={catalog.data} values={ai} onToggle={(k, on) => setAi({ ...ai, [k]: on })}
        note="Có thể đổi lại sau khi tạo, trong phần Sửa của kỳ thi." />}
      <div className="cluster" style={{ marginTop: 16 }}>
        <button onClick={() => { setTouched({ code: true, title: true, duration_minutes: true, per_question_seconds: true }); if (!invalid) create(); }}
          disabled={act.busy}><Icon name="plus" size={16} />Tạo kỳ thi</button>
        {invalid && Object.keys(touched).length > 0 && <span className="muted">Sửa các ô báo đỏ ở trên trước khi tạo.</span>}
      </div>
      <Err msg={act.error || catalog.error} />
    </Card>
  );
}

export default function Exams() {
  const exams = useLoad(() => api<AdminExam[]>("staff", "/api/admin/exams"));
  const qs = useLoad(() => api<Question[]>("staff", "/api/admin/questions"));
  const catalog = useAiFeatureCatalog();
  const [open, setOpen] = useState<number | null>(null);
  const [creating, setCreating] = useState(false);
  const list = exams.data || [];
  const current = list.find((x) => x.id === open);
  const aiOn = (e: AdminExam) => catalog.data ? `${catalog.data.filter((x) => e.ai_features?.[x.key] ?? x.default).length}/${catalog.data.length}` : "–";

  return (
    <>
      {creating
        ? <CreateExam onCreated={(id) => { setCreating(false); setOpen(id); exams.reload(); }} />
        : null}
      <Card title="Kỳ thi" subtitle={`${list.length} kỳ thi`}
        actions={<button className={creating ? "secondary" : ""} onClick={() => setCreating(!creating)}>
          <Icon name={creating ? "x" : "plus"} size={16} />{creating ? "Đóng form" : "Tạo kỳ thi"}</button>}>
        <Err msg={exams.error} />
        {!list.length ? <Empty icon="calendar" title="Chưa có kỳ thi nào">Bấm "Tạo kỳ thi" để bắt đầu.</Empty> : (
          <div className="table-wrap"><table>
            <thead><tr><th>Kỳ thi</th><th>Số câu</th><th>Thí sinh</th><th>AI bật</th><th>Trạng thái</th><th /></tr></thead>
            <tbody>{list.map((e) => (
              <tr key={e.id} className="clickable" onClick={() => setOpen(open === e.id ? null : e.id)}>
                <td><b>{e.title}</b><span className="sub">{e.code} · {e.duration_minutes} phút</span></td>
                <td className="num">{e.question_ids.length}</td>
                <td className="num">{e.registrations}</td>
                <td className="num"><Icon name="cpu" size={14} /> {aiOn(e)}</td>
                <td><StatusBadge status={e.status} /></td>
                <td style={{ textAlign: "right" }}><button className={open === e.id ? "" : "secondary"} onClick={(ev) => { ev.stopPropagation(); setOpen(open === e.id ? null : e.id); }}>
                  {open === e.id ? "Đang sửa" : "Sửa"}</button></td>
              </tr>
            ))}</tbody>
          </table></div>
        )}
      </Card>
      {current && qs.data && (
        <ExamEditor key={current.id} exam={current} questions={qs.data} catalog={catalog.data}
          onChange={exams.reload} onClose={() => setOpen(null)} />
      )}
    </>
  );
}
