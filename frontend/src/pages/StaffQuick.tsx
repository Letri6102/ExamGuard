import { useEffect, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, auth } from "../api";
import { CenterLayout } from "../components/Layout";
import { Err } from "../components/ui";

/** Lối vào thử nhanh cho giám thị/quản trị: bỏ qua mật khẩu. Chỉ chạy khi server bật DEV_QUICK_LOGIN=1. */
export default function StaffQuick() {
  const nav = useNavigate();
  const [sp] = useSearchParams();
  const [err, setErr] = useState("");
  const done = useRef(false);
  const role = sp.get("role") === "admin" ? "admin" : "proctor";
  useEffect(() => {
    if (done.current) return;   // StrictMode gọi effect hai lần
    done.current = true;
    (async () => {
      try {
        const r = await api(null, "/api/auth/dev-staff-login", { method: "POST", json: { role } });
        auth.set("staff", r.token, r.user);
        nav(r.user.role === "admin" ? "/admin" : "/proctor", { replace: true });
      } catch (e: any) {
        setErr(e.message);
      }
    })();
  }, [role, nav]);
  return (
    <CenterLayout>
      <div className="card">
        <h2>Vào thẳng ({role === "admin" ? "quản trị" : "giám thị"}) — chế độ thử</h2>
        <Err msg={err} />
        <p className="muted">
          {err ? "Server phải chạy với DEV_QUICK_LOGIN=1." : "Đang vào…"}
        </p>
      </div>
    </CenterLayout>
  );
}
