import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, auth } from "../../api";
import Icon from "../../components/Icon";
import { CenterLayout } from "../../components/Layout";
import { Alert, Err, useAction } from "../../components/ui";

type Mode = "code" | "join";
type Joined = { code: string; access: string; next: string };

const FIELDS = [
  { key: "exam_code", label: "Mã kỳ thi", hint: "VD: DEMO01" },
  { key: "candidate_code", label: "Số báo danh", hint: "" },
  { key: "access_code", label: "Mã dự thi (trên giấy báo)", hint: "" },
] as const;

const nextPage = (status: string) => (status === "in_progress" ? "/exam/take" : "/exam/check");

export default function CandidateLogin() {
  const nav = useNavigate();
  const [mode, setMode] = useState<Mode>("code");
  const [f, setF] = useState({ exam_code: "", candidate_code: "", access_code: "" });
  const [name, setName] = useState("");
  const [joined, setJoined] = useState<Joined | null>(null);
  const act = useAction();

  const submit = (e: FormEvent) => {
    e.preventDefault();
    act.run(async () => {
      if (mode === "code") {
        const r = await api(null, "/api/auth/candidate-login", { method: "POST", json: f });
        auth.set("candidate", r.token, r);
        nav(nextPage(r.attempt.status));
      } else {
        const r = await api(null, "/api/auth/join", { method: "POST", json: { exam_code: f.exam_code, full_name: name } });
        auth.set("candidate", r.token, r);
        setJoined({ code: r.candidate.code, access: r.access_code, next: nextPage(r.attempt.status) });
      }
    });
  };

  if (joined) {
    return (
      <CenterLayout>
        <div className="card">
          <div className="result-icon ok"><Icon name="check" size={26} /></div>
          <h2 style={{ textAlign: "center" }}>Đã tham gia kỳ thi</h2>
          <p className="lead" style={{ textAlign: "center" }}>Ghi lại hai mã dưới đây để đăng nhập lại nếu lỡ đóng trang.</p>
          <div className="code-pair">
            <div><span className="muted">Số báo danh</span><b>{joined.code}</b></div>
            <div><span className="muted">Mã dự thi</span><b>{joined.access}</b></div>
          </div>
          <button className="block" style={{ marginTop: 18 }} onClick={() => nav(joined.next)}>Tiếp tục kiểm tra thiết bị <Icon name="arrowRight" size={16} /></button>
        </div>
      </CenterLayout>
    );
  }

  const ready = mode === "code" ? Object.values(f).every((v) => v.trim()) : f.exam_code.trim() && name.trim().length >= 2;
  return (
    <CenterLayout>
      <form className="card" onSubmit={submit}>
        <h2>Vào phòng thi</h2>
        <div className="segmented" role="group" aria-label="Cách vào thi" style={{ margin: "10px 0 4px" }}>
          <button type="button" className={mode === "code" ? "active" : ""} onClick={() => { setMode("code"); act.setError(""); }}>Có mã dự thi</button>
          <button type="button" className={mode === "join" ? "active" : ""} onClick={() => { setMode("join"); act.setError(""); }}>Tham gia bằng họ tên</button>
        </div>
        {mode === "code" ? (
          <>
            <p className="lead">Nhập thông tin trên giấy báo dự thi.</p>
            {FIELDS.map(({ key, label, hint }) => (
              <div key={key}>
                <label htmlFor={key}>{label}</label>
                <input id={key} value={f[key]} autoComplete="off" placeholder={hint} onChange={(e) => setF({ ...f, [key]: e.target.value })} />
              </div>
            ))}
          </>
        ) : (
          <>
            <p className="lead">Chỉ dùng được với kỳ thi mà ban tổ chức cho phép tham gia tự do.</p>
            <label htmlFor="j-exam">Mã kỳ thi</label>
            <input id="j-exam" value={f.exam_code} autoComplete="off" placeholder="VD: test1" onChange={(e) => setF({ ...f, exam_code: e.target.value })} />
            <label htmlFor="j-name">Họ và tên</label>
            <input id="j-name" value={name} autoComplete="name" placeholder="VD: Nguyễn Văn A" onChange={(e) => setName(e.target.value)} />
            <Alert tone="info">Hệ thống sẽ tự cấp số báo danh và mã dự thi cho bạn.</Alert>
          </>
        )}
        <Err msg={act.error} />
        <button className="block" style={{ marginTop: 18 }} disabled={act.busy || !ready}>
          {act.busy ? "Đang kiểm tra…" : <>{mode === "code" ? "Tiếp tục" : "Tham gia"} <Icon name="arrowRight" size={16} /></>}
        </button>
        <div className="privacy-note">
          <Icon name="shieldCheck" size={18} />
          <span>Bài thi dùng camera và micro trên máy bạn. Hình và tiếng <b>không</b> được truyền liên tục. Máy gửi các chỉ số tổng hợp
            và <b>ảnh chụp từ camera (có khuôn mặt rõ)</b> khoảng 2 giây một lần; nếu kỳ thi bật, máy còn gửi <b>đoạn clip có hình và tiếng</b>
            khoảng 20 giây quanh các sự kiện bất thường (bạn sẽ được hỏi đồng ý trước khi làm bài). Ảnh và clip chỉ được lưu làm bằng chứng khi bị gắn cờ và
            chỉ cán bộ coi thi được xem (mỗi lần xem đều ghi nhật ký). Ảnh khuôn mặt để xác thực danh tính bị xóa sau khi xử lý.</span>
        </div>
      </form>
    </CenterLayout>
  );
}
