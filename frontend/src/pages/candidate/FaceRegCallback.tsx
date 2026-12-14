import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, ApiError, errorText } from "../../api";
import Icon from "../../components/Icon";
import { CenterLayout } from "../../components/Layout";
import { Err } from "../../components/ui";

/** FaceReg chuyển về đây sau check-in: /exam/facereg-callback?ftoken=... */
export default function FaceRegCallback() {
  const [q] = useSearchParams();
  const nav = useNavigate();
  const [err, setErr] = useState("");
  useEffect(() => {
    const ftoken = q.get("ftoken") || q.get("token") || "";
    if (!ftoken) { setErr("Thiếu mã check-in từ FaceReg."); return; }
    api("candidate", "/api/exam/facereg/callback", { method: "POST", json: { ftoken } })
      .then(() => nav("/exam/check", { replace: true }))
      .catch((e) => setErr(e instanceof ApiError && e.status === 401 ? "Phiên đăng nhập đã hết, hãy đăng nhập lại (cùng trình duyệt)." : errorText(e)));
  }, [q, nav]);
  return (
    <CenterLayout>
      <div className="card" style={{ textAlign: "center" }}>
        <div className="result-icon info"><Icon name={err ? "alert" : "loader"} size={26} /></div>
        <h2>Đang xác nhận kết quả xác thực khuôn mặt…</h2>
        <Err msg={err} />
      </div>
    </CenterLayout>
  );
}
