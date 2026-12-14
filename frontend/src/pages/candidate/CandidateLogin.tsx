import { useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, auth } from "../../api";
import Icon from "../../components/Icon";
import { CenterLayout } from "../../components/Layout";
import { Err, useAction } from "../../components/ui";

const FIELDS = [
  { key: "exam_code", label: "Mã kỳ thi", hint: "VD: DEMO01" },
  { key: "candidate_code", label: "Số báo danh", hint: "" },
  { key: "access_code", label: "Mã dự thi (trên giấy báo)", hint: "" },
] as const;

export default function CandidateLogin() {
  const nav = useNavigate();
  const [f, setF] = useState({ exam_code: "", candidate_code: "", access_code: "" });
  const act = useAction();
  const submit = (e: FormEvent) => {
    e.preventDefault();
    act.run(async () => {
      const r = await api(null, "/api/auth/candidate-login", { method: "POST", json: f });
      auth.set("candidate", r.token, r);
      nav(r.attempt.status === "in_progress" ? "/exam/take" : "/exam/check");
    });
  };
  return (
    <CenterLayout>
      <form className="card" onSubmit={submit}>
        <h2>Vào phòng thi</h2>
        <p className="lead">Nhập thông tin trên giấy báo dự thi.</p>
        {FIELDS.map(({ key, label, hint }) => (
          <div key={key}>
            <label htmlFor={key}>{label}</label>
            <input id={key} value={f[key]} autoComplete="off" placeholder={hint} onChange={(e) => setF({ ...f, [key]: e.target.value })} />
          </div>
        ))}
        <Err msg={act.error} />
        <button className="block" style={{ marginTop: 18 }} disabled={act.busy || Object.values(f).some((v) => !v.trim())}>
          {act.busy ? "Đang kiểm tra…" : <>Tiếp tục <Icon name="arrowRight" size={16} /></>}
        </button>
        <div className="privacy-note">
          <Icon name="shieldCheck" size={18} />
          <span>Bài thi dùng camera và micro trên máy bạn. <b>Âm thanh không bao giờ được gửi đi.</b> Máy gửi các chỉ số tổng hợp,
            khung hình đã làm mờ khuôn mặt, và ảnh khuôn mặt định kỳ để xác thực danh tính (xóa sau khi xử lý). Khi hệ thống phát hiện
            dấu hiệu bất thường, máy bạn gửi thêm một <b>đoạn video ngắn (khoảng 10 giây trước và sau, không làm mờ mặt)</b> để
            giám thị xem xét. Ngoài những lúc đó, không có video nào rời khỏi máy bạn.</span>
        </div>
      </form>
    </CenterLayout>
  );
}
