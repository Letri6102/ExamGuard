import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, apiBlob, fmtSec, fmtTime } from "../../api";
import Icon from "../../components/Icon";
import { StaffLayout } from "../../components/Layout";
import RiskTimeline from "../../components/RiskTimeline";
import { Badge, Card, Empty, Err, Ok, RiskBar, StatCard, StatusBadge, STATUS_VI, useAction, useLoad } from "../../components/ui";
import { WARNINGS, type WarningCode } from "../../monitor/warnings";

const MOD_VI: Record<string, string> = { face: "Khuôn mặt", identity: "Danh tính", object: "Vật thể", audio: "Âm thanh",
  browser: "Trình duyệt", keystroke: "Nhịp gõ", answer: "Bài làm", system: "Hệ thống" };
const EV_VI: Record<string, string> = { tab_hidden: "Rời tab", tab_visible: "Quay lại tab", window_blur: "Mất focus cửa sổ",
  window_focus: "Quay lại cửa sổ", fullscreen_exit: "Thoát toàn màn hình", fullscreen_enter: "Vào lại toàn màn hình",
  paste_blocked: "Chặn dán", copy_blocked: "Chặn sao chép", screenshot: "Chụp màn hình", drop_blocked: "Chặn kéo thả",
  screen_change: "Đổi cấu hình màn hình", burst: "Chụp chùm khung", q_view: "Xem câu", warning: "Đã cảnh báo thí sinh",
  warning_ack: "Thí sinh bấm \"Tôi đã hiểu\"", proctor_warning: "Giám thị gửi cảnh báo" };
const SCREENSHOT_VI: Record<string, string> = { printscreen: "phím PrintScreen",
  modifier_combo: "Cmd/Win + Shift nhấn rồi thả (chụp toàn màn hình trên Mac)", region_overlay: "lớp chọn vùng chụp hiện lên" };
const PRESETS = ["Vui lòng nhìn vào màn hình bài thi.", "Không trao đổi với người khác trong giờ thi.",
  "Hãy cất điện thoại ra khỏi tầm tay.", "Hãy quay lại chế độ toàn màn hình.", "Hãy ngồi ngay ngắn trước camera."];
const VERDICT_VI: Record<string, string> = { clean: "Không gian lận", cheating: "Có gian lận", unsure: "Chưa chắc" };

function eventDetail(kind: string, d: any): string {
  if (kind === "warning" || kind === "warning_ack") {
    const title = WARNINGS[d?.code as WarningCode]?.title ?? d?.code;
    if (kind === "warning_ack") return title;
    return `${title}${d?.text ? `: "${d.text}"` : ""} (lần ${d?.n ?? "?"}, ${d?.mode === "modal" ? "hộp thoại" : "thông báo"})`;
  }
  if (kind === "screenshot") return d?.method === "shortcut" ? `phím tắt ${d?.key ?? ""}`.trim() : SCREENSHOT_VI[d?.method] || "";
  if (kind === "proctor_warning") return `"${d?.text}" · ${d?.by} · ${d?.delivered ? "đã tới màn hình thí sinh" : "thí sinh không kết nối"}`;
  return JSON.stringify(d) === "{}" ? "" : JSON.stringify(d);
}

function SendWarning({ attemptId, active, onSent }: { attemptId: number; active: boolean; onSent: () => void }) {
  const [msg, setMsg] = useState("");
  const act = useAction();
  const send = async () => {
    let delivered = false;
    const ok = await act.run(async () => {
      ({ delivered } = await api("staff", `/api/proctor/attempts/${attemptId}/warn`, { method: "POST", json: { message: msg } }));
    });
    if (!ok) return;
    act.setMessage(delivered ? "Đã hiện trên màn hình thí sinh." : "Thí sinh đang mất kết nối: cảnh báo chưa tới, nhưng đã được ghi lại.");
    setMsg("");
    onSent();
  };
  return (
    <Card title="Gửi cảnh báo cho thí sinh" subtitle="Hiện ngay trên màn hình thí sinh và được ghi vào dòng thời gian.">
      {!active ? <Empty icon="send" title="Chỉ gửi được khi thí sinh đang làm bài" /> : (
        <>
          <div className="chips">{PRESETS.map((p) => <button key={p} className="chip" onClick={() => setMsg(p)}>{p}</button>)}</div>
          <div className="row" style={{ marginTop: 12 }}>
            <input value={msg} maxLength={300} onChange={(e) => setMsg(e.target.value)} placeholder="Nội dung cảnh báo" aria-label="Nội dung cảnh báo" />
            <button className="danger shrink" onClick={send} disabled={msg.trim().length < 3 || act.busy}><Icon name="send" size={16} />Gửi cảnh báo</button>
          </div>
          <Ok msg={act.message} /><Err msg={act.error} />
        </>
      )}
    </Card>
  );
}

function Evidence({ flagId, names }: { flagId: number; names: string[] }) {
  const [urls, setUrls] = useState<string[]>([]);
  const [show, setShow] = useState(false);
  useEffect(() => {
    if (!show) return;
    let alive = true;
    Promise.all(names.map((n) => apiBlob(`/api/proctor/flags/${flagId}/evidence/${encodeURIComponent(n)}`).then(URL.createObjectURL).catch(() => "")))
      .then((u) => alive && setUrls(u.filter(Boolean)));
    return () => { alive = false; };
  }, [show, flagId, names]);
  if (!names.length) return <span className="muted">Không giữ khung bằng chứng.</span>;
  if (!show) return <button className="secondary sm" onClick={() => setShow(true)}><Icon name="eye" size={15} />Xem {names.length} khung (mặt đã làm mờ, có ghi nhật ký)</button>;
  return <div className="evidence">{urls.map((u, i) => <a key={i} href={u} target="_blank" rel="noreferrer"><img src={u} alt={`Khung bằng chứng ${i + 1}`} /></a>)}</div>;
}

function WindowInspector({ attemptId, t, names }: { attemptId: number; t: number; names: string[] }) {
  const { data } = useLoad(() => api("staff", `/api/proctor/attempts/${attemptId}/windows?start=${Math.max(0, t - 4)}&end=${t + 4}`), [attemptId, t]);
  const row = data?.rows?.reduce((best: any, r: any) => (!best || Math.abs(r.t - t) < Math.abs(best.t - t) ? r : best), null);
  if (!row) return null;
  const nonZero = names.map((n, i) => [n, row.v[i]] as [string, number]).filter(([, v]) => v);
  return (
    <div className="card flat" style={{ marginBottom: 0 }}>
      <div className="section-title">Đặc trưng tại {fmtSec(row.t)} · điểm cửa sổ {row.s.toFixed(2)}</div>
      <div className="feature-dump">{nonZero.map(([n, v]) => `${n}=${Math.round(v * 100) / 100}`).join(" · ") || "Tất cả bằng 0"}</div>
    </div>
  );
}

function Flags({ flags, onChange }: { flags: any[]; onChange: () => void }) {
  const [notes, setNotes] = useState<Record<number, string>>({});
  const act = useAction();
  const review = (id: number, status: string) =>
    act.run(() => api("staff", `/api/proctor/flags/${id}/review`, { method: "POST", json: { status, note: notes[id] || "" } })).then((ok) => ok && onChange());
  const open = flags.filter((f) => f.status === "open").length;
  return (
    <Card title="Cờ" subtitle={flags.length ? `${flags.length} cờ · ${open} đang chờ xử lý` : undefined}>
      {!flags.length && <Empty icon="flag" title="Không có cờ" />}
      {flags.map((f) => (
        <div key={f.id} className={`flag-item ${f.status}`}>
          <div className="cluster" style={{ justifyContent: "space-between" }}>
            <div><b className="num">{fmtSec(f.start_t)} – {fmtSec(f.end_t)}</b> <span className="muted">· điểm {Math.round(f.score)}</span></div>
            <Badge tone={f.status === "confirmed" ? "bad" : f.status === "dismissed" ? undefined : "warn"} dot>{STATUS_VI[f.status]}</Badge>
          </div>
          <ul>{f.reasons.map(([label, n]: [string, number]) => <li key={label}>{label} <span className="muted">×{n}</span></li>)}</ul>
          <Evidence flagId={f.id} names={f.evidence} />
          <div className="row" style={{ marginTop: 12 }}>
            <input placeholder="Ghi chú của giám thị" aria-label="Ghi chú của giám thị" value={notes[f.id] ?? f.note ?? ""}
              onChange={(e) => setNotes({ ...notes, [f.id]: e.target.value })} />
            <button className="danger shrink" disabled={act.busy} onClick={() => review(f.id, "confirmed")}>Xác nhận gian lận</button>
            <button className="secondary shrink" disabled={act.busy} onClick={() => review(f.id, "dismissed")}>Bác cờ</button>
          </div>
        </div>
      ))}
      <Err msg={act.error} />
    </Card>
  );
}

function SessionReview({ attemptId, reviews, onChange }: { attemptId: number; reviews: any[]; onChange: () => void }) {
  const [verdict, setVerdict] = useState("clean");
  const [note, setNote] = useState("");
  const act = useAction();
  const save = () => act.run(() => api("staff", `/api/proctor/attempts/${attemptId}/session-review`, { method: "POST", json: { verdict, note } }))
    .then((ok) => { if (ok) { setNote(""); onChange(); } });
  return (
    <Card title="Rà soát cả phiên" subtitle="Dùng cho phiên trong mẫu ngẫu nhiên để ước lượng tỉ lệ bỏ sót, hoặc khi giám thị muốn kết luận chung.">
      {reviews.map((r, k) => (
        <div key={k} className="muted" style={{ marginBottom: 6 }}>{fmtTime(r.at)} · {r.by}: <b>{VERDICT_VI[r.verdict] || r.verdict}</b> {r.note}</div>
      ))}
      <div className="row">
        <div className="shrink"><label htmlFor="verdict">Kết luận</label>
          <select id="verdict" value={verdict} onChange={(e) => setVerdict(e.target.value)}>
            {Object.entries(VERDICT_VI).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select></div>
        <div><label htmlFor="vnote">Ghi chú</label><input id="vnote" value={note} onChange={(e) => setNote(e.target.value)} /></div>
        <button className="shrink" onClick={save} disabled={act.busy}>Lưu kết luận</button>
      </div>
      <Err msg={act.error} />
    </Card>
  );
}

export default function AttemptDetail() {
  const { id } = useParams();
  const { data: d, error, reload } = useLoad(() => api("staff", `/api/proctor/attempts/${id}`), [id]);
  const [pickT, setPickT] = useState<number | null>(null);
  const events = (d?.events || []).filter((e: any) => e.kind !== "q_view");

  return (
    <StaffLayout title={d ? d.candidate.full_name : "Chi tiết phiên"}
      subtitle={d ? <>SBD {d.candidate.code} · mã giả danh {d.attempt.pseudonym} · watermark {d.attempt.watermark}</> : undefined}
      actions={<><Link to="/proctor"><button className="secondary"><Icon name="arrowLeft" size={16} />Danh sách</button></Link>
        {d && <StatusBadge status={d.attempt.status} />}</>}>
      <Err msg={error} />
      {d && (
        <>
          <div className="stats">
            <StatCard icon="activity" label="Rủi ro hiện tại"><RiskBar value={d.attempt.risk} /></StatCard>
            <StatCard icon="alert" tone={d.attempt.peak >= 60 ? "bad" : "ok"} label="Cao nhất" value={Math.round(d.attempt.peak)} />
            <StatCard icon="cpu" label="Hạng máy" value={d.attempt.tier} />
            <StatCard icon="user" label="FaceReg check-in" value={d.attempt.facereg_status || "–"} small />
            <StatCard icon="checkCircle" label="Điểm bài làm" value={d.attempt.score ?? "–"} />
          </div>

          <Card title="Diễn biến rủi ro" subtitle="Bấm vào đồ thị để xem đặc trưng tại thời điểm đó. Vùng đỏ là cờ, vạch trên cùng là sự kiện.">
            <RiskTimeline points={d.timeline} flags={d.flags} events={d.events} threshold={60} onPick={setPickT} />
            <div className="coverage">
              {Object.entries(d.modality_coverage).map(([m, v]) => (
                <div key={m}>{MOD_VI[m] || m} · {Math.round((v as number) * 100)}%
                  <div className="level"><span style={{ width: `${Math.round((v as number) * 100)}%` }} /></div></div>
              ))}
            </div>
            {pickT !== null && <div style={{ marginTop: 14 }}><WindowInspector attemptId={d.attempt.id} t={pickT} names={d.feature_names} /></div>}
          </Card>

          <SendWarning attemptId={d.attempt.id} active={d.attempt.status === "in_progress"} onSent={reload} />
          <Flags flags={d.flags} onChange={reload} />

          <div className="grid2">
            <Card title="Xác thực lại danh tính" subtitle="Kết quả so khớp với FaceReg trong giờ thi">
              {!d.identity.length ? <Empty icon="user" title="Chưa có lần xác thực lại" /> : (
                <div className="table-wrap scroll"><table>
                  <thead><tr><th>Lúc</th><th>Kết quả</th><th>Điểm</th><th>Lý do</th></tr></thead>
                  <tbody>{d.identity.map((i: any, k: number) => (
                    <tr key={k}><td className="num">{fmtSec(i.t)}</td><td><Badge tone={i.status === "OK" ? "ok" : "bad"}>{i.status}</Badge></td>
                      <td className="num">{i.score?.toFixed?.(3) ?? "–"}</td><td>{i.reason === "reappear" ? "mặt xuất hiện lại" : "định kỳ"}</td></tr>
                  ))}</tbody>
                </table></div>
              )}
            </Card>
            <Card title="Sự kiện trình duyệt" subtitle={`${events.length} sự kiện`}>
              {!events.length ? <Empty icon="monitor" title="Không có sự kiện" /> : (
                <div className="table-wrap scroll"><table>
                  <thead><tr><th>Lúc</th><th>Sự kiện</th><th>Chi tiết</th></tr></thead>
                  <tbody>{events.slice(-300).map((e: any, k: number) => (
                    <tr key={k}><td className="num">{fmtSec(e.t)}</td><td>{EV_VI[e.kind] || e.kind}</td><td className="muted">{eventDetail(e.kind, e.detail)}</td></tr>
                  ))}</tbody>
                </table></div>
              )}
            </Card>
          </div>

          <SessionReview attemptId={d.attempt.id} reviews={d.reviews} onChange={reload} />
        </>
      )}
    </StaffLayout>
  );
}
