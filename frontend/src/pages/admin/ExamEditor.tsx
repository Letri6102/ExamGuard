/** Phần "Sửa" một kỳ thi: trạng thái, tính năng AI, đề, danh sách thí sinh — mỗi phần một tab. */
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, downloadFile } from "../../api";
import { AiFeatureSwitches, type AiFeatureInfo, type AiFeatureValues } from "../../components/AiFeatures";
import Icon from "../../components/Icon";
import { Badge, Card, Empty, Err, fold, Ok, SearchBox, StatusBadge, Tabs, useAction, useLoad } from "../../components/ui";
import type { AdminExam, Question, Registration } from "../../types";

type Tab = "overview" | "ai" | "questions" | "candidates";
const TYPE_VI: Record<Question["type"], string> = { single: "Một đáp án", multi: "Nhiều đáp án", numeric: "Số", essay: "Tự luận" };

const SETTINGS_KEYS = ["code", "title", "duration_minutes", "per_question_seconds", "shuffle_questions", "shuffle_options",
  "use_variants", "allow_back", "require_facereg", "open_join"] as const;

/** Bật/tắt một cài đặt của kỳ thi: PUT gửi đủ ExamIn (không gửi ai_features nên cấu hình AI được giữ nguyên). */
function SettingSwitch({ exam, k, label, desc, onChange }: {
  exam: AdminExam; k: "open_join" | "require_facereg"; label: string; desc: string; onChange: () => void;
}) {
  const act = useAction();
  const flip = () => act.run(() => api("staff", `/api/admin/exams/${exam.id}`, { method: "PUT",
    json: { ...Object.fromEntries(SETTINGS_KEYS.map((x) => [x, exam[x]])), [k]: !exam[k] } })).then((ok) => ok && onChange());
  const id = `set-${k}`;
  return (
    <div className="feature-item">
      <div className="feature-text"><div className="feature-label" id={id}>{label}</div><div className="feature-desc">{desc}</div>
        <Err msg={act.error} /></div>
      <button type="button" role="switch" className="switch" aria-checked={exam[k]} aria-labelledby={id} disabled={act.busy} onClick={flip} />
    </div>
  );
}

function Overview({ exam, onChange }: { exam: AdminExam; onChange: () => void }) {
  const facts: [string, string][] = [
    ["Thời gian", `${exam.duration_minutes} phút`],
    ["Giới hạn mỗi câu", exam.per_question_seconds ? `${exam.per_question_seconds} giây` : "Không"],
    ["Hoán vị câu / đáp án", `${exam.shuffle_questions ? "Có" : "Không"} / ${exam.shuffle_options ? "Có" : "Không"}`],
    ["Cách diễn đạt khác", exam.use_variants ? "Có" : "Không"],
    ["Quay lại câu trước", exam.allow_back ? "Cho phép" : "Không"],
  ];
  return (
    <>
      <div className="section-title">Tham gia và xác thực</div>
      <div className="feature-list" style={{ marginBottom: 20 }}>
        <SettingSwitch exam={exam} k="open_join" onChange={onChange} label="Cho phép bất kỳ ai tham gia"
          desc={`Ai biết mã kỳ thi (${exam.code}) cũng vào thi được bằng họ tên, không cần danh sách hay mã dự thi; hệ thống tự cấp số báo danh. Chỉ nên dùng để thử.`} />
        <SettingSwitch exam={exam} k="require_facereg" onChange={onChange} label="Bắt buộc xác thực FaceReg"
          desc="Thí sinh phải so khớp khuôn mặt với ảnh đăng ký trước khi làm bài. Server chưa cấu hình FaceReg thì phải tắt mục này, nếu không thí sinh sẽ bị chặn ở bước kiểm tra." />
      </div>
      <div className="section-title">Cấu hình</div>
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
  // "Chọn tất cả" áp dụng cho các câu đang hiện (sau khi lọc), giữ nguyên các câu đã chọn nhưng đang bị ẩn
  const shownIds = shown.map((x) => x.id);
  const shownSelected = shownIds.filter((id) => sel.includes(id)).length;
  const allShown = shownIds.length > 0 && shownSelected === shownIds.length;
  const someShown = shownSelected > 0 && !allShown;
  const allBox = useRef<HTMLInputElement>(null);
  useEffect(() => { if (allBox.current) allBox.current.indeterminate = someShown; }, [someShown]);
  const toggleAll = () => setSel(allShown
    ? sel.filter((id) => !shownIds.includes(id))
    : [...sel, ...shownIds.filter((id) => !sel.includes(id))]);
  return (
    <>
      <div className="toolbar">
        <div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Tìm câu hỏi theo nội dung, ngân hàng, số thứ tự…" /></div>
        <Badge tone="info">Đã chọn {sel.length}</Badge>
        <button onClick={save} disabled={act.busy || !dirty}>Lưu đề</button>
      </div>
      {!questions.length ? <Empty icon="book" title="Ngân hàng câu hỏi trống">Thêm câu hỏi ở tab "Ngân hàng câu hỏi".</Empty> : (
        <div className="list-select">
          {shownIds.length > 0 && (
            <label className="select-all">
              <input ref={allBox} type="checkbox" checked={allShown} onChange={toggleAll} />
              <span><b>{allShown ? "Bỏ chọn tất cả" : "Chọn tất cả"}</b> <span className="muted">
                ({shownSelected}/{shownIds.length} {q ? "câu khớp tìm kiếm" : "câu"})</span></span>
            </label>
          )}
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

/**
 * Thanh khởi chạy kỳ thi, luôn hiện trên mọi tab: còn thiếu gì, và nút chính theo trạng thái
 * (Nháp -> Bắt đầu kỳ thi, Đang mở -> Kết thúc, Đã đóng -> Mở lại). Server chỉ chặn mở khi chưa có câu hỏi.
 */
function LaunchBar({ exam, aiOn, aiTotal, onChange, goTab }: {
  exam: AdminExam; aiOn: number; aiTotal: number; onChange: () => void; goTab: (t: Tab) => void;
}) {
  const nav = useNavigate();
  const act = useAction();
  const nQ = exam.question_ids.length;
  const nC = exam.registrations;
  const setStatus = (status: "open" | "closed", ok: string) =>
    act.run(() => api("staff", `/api/admin/exams/${exam.id}/status`, { method: "POST", json: { status } }), ok).then((done) => done && onChange());
  const start = () => {
    if (!nC && !exam.open_join && !confirm("Kỳ thi chưa có thí sinh nào. Vẫn bắt đầu? (Có thể nhập danh sách thí sinh sau.)")) return;
    setStatus("open", "Kỳ thi đã bắt đầu: thí sinh vào thi được ngay.");
  };
  const end = () => {
    if (confirm(`Kết thúc kỳ thi "${exam.title}"? Thí sinh sẽ không vào thi được nữa; bài đang làm vẫn nộp được tới hết giờ của mỗi người.`)) {
      setStatus("closed", "Kỳ thi đã kết thúc.");
    }
  };
  const monitor = () => {
    try { sessionStorage.setItem("eg_exam", String(exam.id)); } catch { /* chế độ riêng tư */ }
    nav("/proctor");
  };
  const check = (ok: boolean, label: string, tab: Tab, required = false) => (
    <button className={`ready-item ${ok ? "is-ok" : required ? "is-bad" : "is-warn"}`} onClick={() => goTab(tab)} title="Mở tab tương ứng">
      <Icon name={ok ? "check" : "alert"} size={14} />{label}
    </button>
  );
  return (
    <div className={`launch-bar ${exam.status}`}>
      <div className="launch-info">
        {exam.status === "draft" && <>
          <b>Kỳ thi đang ở trạng thái nháp</b>
          <div className="cluster">
            {check(nQ > 0, nQ ? `${nQ} câu hỏi` : "Chưa có câu hỏi", "questions", true)}
            {exam.open_join
              ? check(true, `Ai cũng tham gia được${nC ? ` · ${nC} thí sinh` : ""}`, "overview")
              : check(nC > 0, nC ? `${nC} thí sinh` : "Chưa có thí sinh", "candidates")}
            {check(true, `AI giám sát ${aiOn}/${aiTotal}`, "ai")}
          </div>
          {!nQ && <span className="muted">Chọn câu hỏi ở tab Câu hỏi rồi bấm "Lưu đề" để bắt đầu được.</span>}
        </>}
        {exam.status === "open" && <>
          <b><span className="live-dot" />Kỳ thi đang diễn ra</b>
          <span className="muted">{exam.open_join
            ? <>Bất kỳ ai cũng vào được: trang "Thí sinh vào thi" → <b>Tham gia bằng họ tên</b>, nhập mã kỳ thi <code>{exam.code}</code> và họ tên.</>
            : <>Thí sinh vào thi tại trang "Thí sinh vào thi" bằng mã kỳ thi <code>{exam.code}</code>, số báo danh và mã dự thi.</>}</span>
        </>}
        {exam.status === "closed" && <>
          <b>Kỳ thi đã kết thúc</b>
          <span className="muted">Có thể chạy phân tích thông đồng cho cả ca thi.</span>
        </>}
      </div>
      <div className="cluster">
        {exam.status === "draft" && (
          <button className="ok" onClick={start} disabled={act.busy || !nQ}><Icon name="play" size={15} />Bắt đầu kỳ thi</button>
        )}
        {exam.status === "open" && <>
          <button className="secondary" onClick={monitor}><Icon name="activity" size={16} />Theo dõi trực tiếp</button>
          <button className="danger" onClick={end} disabled={act.busy}>Kết thúc kỳ thi</button>
        </>}
        {exam.status === "closed" && <>
          <button className="secondary" onClick={() => { try { sessionStorage.setItem("eg_exam", String(exam.id)); } catch { /* bỏ qua */ } nav("/proctor/collusion"); }}>
            <Icon name="link" size={16} />Phân tích thông đồng</button>
          <button className="secondary" onClick={() => setStatus("open", "Đã mở lại kỳ thi.")} disabled={act.busy}><Icon name="play" size={15} />Mở lại</button>
        </>}
      </div>
      {(act.message || act.error) && <div style={{ flexBasis: "100%" }}><Ok msg={act.message} /><Err msg={act.error} /></div>}
    </div>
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
      <LaunchBar exam={exam} onChange={onChange} goTab={setTab}
        aiOn={catalog ? catalog.filter((f) => exam.ai_features?.[f.key] ?? f.default).length : 0} aiTotal={catalog?.length ?? 0} />
      <Tabs tabs={tabs} active={tab} onChange={setTab} />
      {tab === "overview" && <Overview exam={exam} onChange={onChange} />}
      {tab === "ai" && <AiTab exam={exam} catalog={catalog} onChange={onChange} />}
      {tab === "questions" && <QuestionsTab exam={exam} questions={questions} onChange={onChange} />}
      {tab === "candidates" && <CandidatesTab exam={exam} onChange={onChange} />}
    </Card>
  );
}
