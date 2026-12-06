import { useState } from "react";
import { api } from "../../api";
import Icon from "../../components/Icon";
import { Badge, Card, Err, Ok, useAction, useLoad } from "../../components/ui";
import type { Staff } from "../../types";

const BLANK = { username: "", password: "", role: "proctor", full_name: "" };

export default function Users() {
  const { data, reload } = useLoad(() => api<Staff[]>("staff", "/api/admin/users"));
  const [f, setF] = useState(BLANK);
  const act = useAction();
  const create = () => act.run(async () => {
    await api("staff", "/api/admin/users", { method: "POST", json: f });
    setF({ ...BLANK, role: f.role });
    reload();
  }, "Đã tạo tài khoản.");
  return (
    <div className="grid2" style={{ alignItems: "start" }}>
      <Card title="Tạo tài khoản" subtitle="Giám thị xem phiên thi và rà soát cờ; quản trị viên có thêm quyền quản lý kỳ thi.">
        <label htmlFor="u-name">Tên đăng nhập</label>
        <input id="u-name" value={f.username} autoComplete="off" onChange={(e) => setF({ ...f, username: e.target.value })} />
        <label htmlFor="u-pass">Mật khẩu (ít nhất 8 ký tự)</label>
        <input id="u-pass" type="password" autoComplete="new-password" value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} />
        <label htmlFor="u-full">Họ tên</label>
        <input id="u-full" value={f.full_name} onChange={(e) => setF({ ...f, full_name: e.target.value })} />
        <label htmlFor="u-role">Vai trò</label>
        <select id="u-role" value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })}>
          <option value="proctor">Giám thị</option><option value="admin">Quản trị viên</option>
        </select>
        <div style={{ marginTop: 16 }}><button onClick={create} disabled={act.busy || !f.username || f.password.length < 8}><Icon name="plus" size={16} />Tạo tài khoản</button></div>
        <Ok msg={act.message} /><Err msg={act.error} />
      </Card>
      <Card title="Tài khoản" subtitle={`${data?.length ?? 0} tài khoản`}>
        <div className="table-wrap"><table>
          <thead><tr><th>Tên đăng nhập</th><th>Họ tên</th><th>Vai trò</th></tr></thead>
          <tbody>{(data || []).map((u) => (
            <tr key={u.id}><td><b>{u.username}</b></td><td>{u.full_name || <span className="muted">–</span>}</td>
              <td><Badge tone={u.role === "admin" ? "info" : undefined}>{u.role === "admin" ? "Quản trị viên" : "Giám thị"}</Badge></td></tr>
          ))}</tbody>
        </table></div>
      </Card>
    </div>
  );
}
