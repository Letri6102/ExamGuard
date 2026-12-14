import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, auth, errorText } from "../../api";
import { CenterLayout } from "../../components/Layout";
import { Alert, Err } from "../../components/ui";

/** Lối vào thử nhanh: bỏ qua mã dự thi. Chỉ chạy khi server bật DEV_QUICK_LOGIN=1. */
export default function QuickLogin() {
  const nav = useNavigate();
  const [sp] = useSearchParams();
  const [err, setErr] = useState("");
  const done = useRef(false);
  const exam = sp.get("exam") || "DEMO01";
  const sv = sp.get("sv") || "SV001";
  useEffect(() => {
    if (done.current) return; // StrictMode gọi effect hai lần
    done.current = true;
    api(null, "/api/auth/dev-login", { method: "POST", json: { exam_code: exam, candidate_code: sv } })
      .then((r) => {
        auth.set("candidate", r.token, r);
        nav(r.attempt.status === "in_progress" ? "/exam/take" : "/exam/check", { replace: true });
      })
      .catch((e) => setErr(errorText(e)));
  }, [exam, sv, nav]);
  return (
    <CenterLayout>
      <div className="card">
        <h2>Vào thẳng phiên thi</h2>
        <p className="lead">Chế độ thử · {exam} / {sv} — bỏ qua mã dự thi.</p>
        <Err msg={err} />
        {err
          ? <Alert tone="info">Server phải chạy với <code>DEV_QUICK_LOGIN=1</code> và đã có dữ liệu demo (<code>python -m app.seed_demo</code>).</Alert>
          : <p className="muted">Đang vào…</p>}
      </div>
    </CenterLayout>
  );
}
