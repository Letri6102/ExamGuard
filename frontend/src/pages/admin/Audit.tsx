import { useState } from "react";
import { api, fmtTime } from "../../api";
import { Card, Empty, fold, SearchBox, useLoad } from "../../components/ui";

type Entry = { id: number; user: string | null; action: string; target: string; detail: string; ip: string; created_at: number };

export default function Audit() {
  const { data } = useLoad(() => api<Entry[]>("staff", "/api/admin/audit"));
  const [q, setQ] = useState("");
  const rows = (data || []).filter((a) => !q || fold(`${a.user} ${a.action} ${a.target} ${a.detail}`).includes(fold(q)));
  return (
    <Card title="Nhật ký truy cập" subtitle="Mọi lần xem bằng chứng, xuất dữ liệu, rà soát và thay đổi cấu hình đều được ghi lại.">
      <div className="toolbar"><div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Lọc theo người, hành động, đối tượng…" /></div></div>
      {!rows.length ? <Empty icon="list" title="Chưa có mục nào" /> : (
        <div className="table-wrap"><table>
          <thead><tr><th>Thời gian</th><th>Người</th><th>Hành động</th><th>Đối tượng</th><th>Chi tiết</th><th>IP</th></tr></thead>
          <tbody>{rows.map((a) => (
            <tr key={a.id}><td className="muted" style={{ whiteSpace: "nowrap" }}>{fmtTime(a.created_at)}</td><td>{a.user || "–"}</td>
              <td><code>{a.action}</code></td><td>{a.target}</td><td className="muted" style={{ maxWidth: 320, wordBreak: "break-word" }}>{a.detail}</td>
              <td className="muted">{a.ip}</td></tr>
          ))}</tbody>
        </table></div>
      )}
    </Card>
  );
}
