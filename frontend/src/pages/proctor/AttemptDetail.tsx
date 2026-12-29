import { useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api, fmtSec, fmtTime } from "../../api";
import { eventDetail, EV_VI } from "../../components/eventLabels";
import FlagList from "../../components/FlagList";
import Icon from "../../components/Icon";
import { StaffLayout } from "../../components/Layout";
import RiskTimeline from "../../components/RiskTimeline";
import { Badge, Card, Empty, Err, Ok, RiskBar, StatCard, StatusBadge, useAction, useLoad } from "../../components/ui";

const MOD_VI: Record<string, string> = { face: "Khuôn mặt", identity: "Danh tính", object: "Vật thể", audio: "Âm thanh",
  browser: "Trình duyệt", keystroke: "Nhịp gõ", answer: "Bài làm", system: "Hệ thống" };
const PRESETS = ["Vui lòng nhìn vào màn hình bài thi.", "Không trao đổi với người khác trong giờ thi.",
  "Hãy cất điện thoại ra khỏi tầm tay.", "Hãy quay lại chế độ toàn màn hình.", "Hãy ngồi ngay ngắn trước camera."];
const VERDICT_VI: Record<string, string> = { clean: "Không gian lận", cheating: "Có gian lận", unsure: "Chưa chắc" };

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
          <FlagList flags={d.flags} onChange={reload} />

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
