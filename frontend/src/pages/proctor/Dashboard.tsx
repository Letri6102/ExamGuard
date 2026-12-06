import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, auth, errorText, fmtTime, wsUrl } from "../../api";
import { ExamSelect, useExamPick } from "../../components/ExamPicker";
import Icon from "../../components/Icon";
import { StaffLayout } from "../../components/Layout";
import { Badge, Card, Empty, Err, fold, RiskBar, SearchBox, StatCard, StatusBadge } from "../../components/ui";
import type { AttemptRow } from "../../types";

const HIGH_RISK = 60;

/** Danh sách phiên của kỳ thi: tải qua REST, cập nhật điểm rủi ro qua WebSocket, đồng bộ lại 30 giây một lần. */
function useLiveAttempts(examId: number | null) {
  const [rows, setRows] = useState<AttemptRow[]>([]);
  const [err, setErr] = useState("");
  const [live, setLive] = useState(false);
  useEffect(() => {
    if (!examId) return;
    let ws: WebSocket | null = null;
    let closed = false;
    const load = () => api<AttemptRow[]>("staff", `/api/proctor/exams/${examId}/attempts`).then(setRows).catch((e) => setErr(errorText(e)));
    load();
    const poll = setInterval(load, 30_000); // trạng thái, cờ mới
    const connect = () => {
      ws = new WebSocket(wsUrl(`/ws/proctor?token=${encodeURIComponent(auth.token("staff"))}&exam_id=${examId}`));
      ws.onopen = () => setLive(true);
      ws.onmessage = (m) => {
        const msg = JSON.parse(m.data);
        if (msg.type !== "attempt") return;
        setRows((prev) => {
          const i = prev.findIndex((r) => r.id === msg.id);
          if (i < 0) { load(); return prev; }
          const next = [...prev];
          const r = next[i];
          next[i] = { ...r, risk: msg.risk, peak: msg.peak, last_seen: msg.last_seen,
            open_flags: msg.flagged && !r.open_flags ? 1 : r.open_flags, flagged: r.flagged || msg.flagged };
          return next;
        });
      };
      ws.onclose = () => { setLive(false); if (!closed) setTimeout(connect, 3000); };
    };
    connect();
    return () => { closed = true; clearInterval(poll); ws?.close(); };
  }, [examId]);
  return { rows, err, live };
}

function lastSeen(t: number | null): string {
  if (!t) return "–";
  return Date.now() / 1000 - t < 15 ? "vừa xong" : fmtTime(t);
}

export default function Dashboard() {
  const nav = useNavigate();
  const [examId, pick, exams] = useExamPick();
  const { rows, err, live } = useLiveAttempts(examId);
  const [filter, setFilter] = useState<"all" | "flagged">("all");
  const [q, setQ] = useState("");

  const shown = useMemo(() => {
    const needle = fold(q.trim());
    return rows
      .filter((r) => filter === "all" || r.open_flags || r.flagged)
      .filter((r) => !needle || fold(`${r.full_name} ${r.candidate_code} ${r.pseudonym}`).includes(needle))
      .sort((a, b) => (b.open_flags - a.open_flags) || (b.risk - a.risk));
  }, [rows, filter, q]);
  const stats = useMemo(() => ({
    inProgress: rows.filter((r) => r.status === "in_progress").length,
    flagged: rows.filter((r) => r.open_flags > 0).length,
    high: rows.filter((r) => r.risk >= HIGH_RISK).length,
    submitted: rows.filter((r) => r.status === "submitted").length,
  }), [rows]);

  return (
    <StaffLayout title="Theo dõi trực tiếp"
      subtitle="Điểm rủi ro do hệ thống tính từ đặc trưng tổng hợp — giám thị xem chi tiết và là người kết luận."
      actions={<><ExamSelect id={examId} pick={pick} exams={exams} />
        <Badge tone={live ? "ok" : "warn"} live={live} dot>{live ? "Trực tiếp" : "Đang kết nối…"}</Badge></>}>
      <div className="stats">
        <StatCard icon="activity" label="Đang làm bài" value={stats.inProgress} hint={`${rows.length} phiên trong kỳ thi`} />
        <StatCard icon="flag" tone={stats.flagged ? "bad" : "ok"} label="Có cờ đang mở" value={stats.flagged} hint="Cần giám thị xem xét" />
        <StatCard icon="alert" tone={stats.high ? "warn" : "ok"} label={`Rủi ro ≥ ${HIGH_RISK}`} value={stats.high} hint="Tại thời điểm hiện tại" />
        <StatCard icon="checkCircle" tone="ok" label="Đã nộp bài" value={stats.submitted} />
      </div>
      <Card>
        <div className="toolbar">
          <div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Tìm theo tên, số báo danh, mã giả danh…" /></div>
          <div className="segmented" role="group" aria-label="Lọc phiên">
            <button className={filter === "all" ? "active" : ""} onClick={() => setFilter("all")}>Tất cả</button>
            <button className={filter === "flagged" ? "active" : ""} onClick={() => setFilter("flagged")}>Có cờ</button>
          </div>
        </div>
        <Err msg={err} />
        {!shown.length ? (
          <Empty icon="users" title={rows.length ? "Không có phiên nào khớp bộ lọc" : "Chưa có thí sinh nào vào thi"} />
        ) : (
          <div className="table-wrap"><table>
            <thead><tr><th>Thí sinh</th><th>Trạng thái</th><th style={{ minWidth: 170 }}>Rủi ro hiện tại</th><th>Cao nhất</th>
              <th>Cờ mở</th><th>Hạng máy</th><th>FaceReg</th><th>Lần cuối</th></tr></thead>
            <tbody>{shown.map((r) => (
              <tr key={r.id} className="clickable" onClick={() => nav(`/proctor/attempt/${r.id}`)}>
                <td>
                  <b>{r.full_name}</b>
                  {r.review_sample && <span title="Nằm trong mẫu rà soát ngẫu nhiên" style={{ color: "var(--warn)", marginLeft: 6 }}><Icon name="star" size={13} /></span>}
                  <span className="sub">{r.candidate_code} · {r.pseudonym}</span>
                </td>
                <td><StatusBadge status={r.status} /></td>
                <td><RiskBar value={r.risk} /></td>
                <td className="num">{Math.round(r.peak)}</td>
                <td>{r.open_flags ? <Badge tone="bad">{r.open_flags}</Badge> : r.flagged ? <Badge>đã xử lý</Badge> : <span className="muted">–</span>}</td>
                <td>{r.tier}</td>
                <td>{r.facereg_status || <span className="muted">–</span>}</td>
                <td className="muted">{lastSeen(r.last_seen)}</td>
              </tr>
            ))}</tbody>
          </table></div>
        )}
        <p className="muted" style={{ marginBottom: 0 }}><Icon name="star" size={12} /> nằm trong mẫu rà soát ngẫu nhiên (để ước lượng tỉ lệ bỏ sót).</p>
      </Card>
    </StaffLayout>
  );
}
