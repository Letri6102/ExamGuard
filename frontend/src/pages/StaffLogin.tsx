import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api, auth } from "../api";
import { CenterLayout } from "../components/Layout";
import { Err, useAction } from "../components/ui";

export default function StaffLogin() {
  const nav = useNavigate();
  const [u, setU] = useState("");
  const [p, setP] = useState("");
  const act = useAction();
  const submit = (e: FormEvent) => {
    e.preventDefault();
    act.run(async () => {
      const r = await api(null, "/api/auth/login", { method: "POST", json: { username: u, password: p } });
      auth.set("staff", r.token, r.user);
      nav("/admin");
    });
  };
  return (
    <CenterLayout>
      <form className="card" onSubmit={submit}>
        <h2>Đăng nhập cán bộ</h2>
        <p className="lead">Dành cho cán bộ coi thi và quản lý kỳ thi.</p>
        <label htmlFor="u">Tên đăng nhập</label>
        <input id="u" value={u} onChange={(e) => setU(e.target.value)} autoComplete="username" autoFocus />
        <label htmlFor="p">Mật khẩu</label>
        <input id="p" type="password" value={p} onChange={(e) => setP(e.target.value)} autoComplete="current-password" />
        <Err msg={act.error} />
        <button className="block" style={{ marginTop: 18 }} disabled={act.busy || !u || !p}>{act.busy ? "Đang đăng nhập…" : "Đăng nhập"}</button>
        <p className="muted" style={{ textAlign: "center", marginBottom: 0 }}>Thí sinh? <Link to="/exam/login">Vào phòng thi</Link></p>
      </form>
    </CenterLayout>
  );
}
