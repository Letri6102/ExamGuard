import { useState } from "react";
import { api, fmtTime } from "../../api";
import { Alert, Card, Empty, Err, Ok, useAction, useLoad } from "../../components/ui";

function mb(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  if (bytes >= 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${bytes} B`;
}

/**
 * Dọn bằng chứng cũ. Hai bước, cố ý: **xem trước** (server chỉ đếm) rồi mới **xóa**.
 * Xóa file là không lấy lại được, và bằng chứng mất thì không dựng lại được từ đâu cả.
 */
export default function Cleanup() {
  const { data, error, reload } = useLoad<any>(() => api("staff", "/api/admin/maintenance/evidence-usage"));
  const [days, setDays] = useState("");
  const [examId, setExamId] = useState("");
  const [preview, setPreview] = useState<any>(null);
  const [done, setDone] = useState("");
  const act = useAction();

  const body = () => ({
    days: days === "" ? null : Number(days),
    exam_id: examId === "" ? null : Number(examId),
  });

  const purge = (dry: boolean) => {
    setDone("");
    return api<any>("staff", "/api/admin/maintenance/purge-evidence", { method: "POST", json: { ...body(), dry_run: dry } });
  };
  const preflight = () => act.run(async () => setPreview(await purge(true)));
  const remove = () => act.run(async () => {
    const r = await purge(false);
    setPreview(null);
    setDone(`Đã xóa ${r.deleted} file (${mb(r.bytes)}).`);
    reload();
  });

  const rows = data?.exams || [];
  return (
    <Card title="Dọn bằng chứng cũ">
      <Err msg={error || act.error} />
      <p className="muted">
        Bằng chứng gồm <b>khung ảnh</b> và <b>clip có hình và tiếng</b> quanh vi phạm, đều rõ mặt thí sinh.
        Không có tác vụ nền nào tự dọn — chỉ xóa khi bấm ở đây. Hạn lưu mặc định hiện tại:{" "}
        <b>{data?.retention_days ?? "?"} ngày</b>.
      </p>
      {!!rows.length && (
        <div className="table-wrap"><table>
          <thead><tr><th>Kỳ thi</th><th className="num">Khung ảnh</th><th className="num">Video</th>
            <th className="num">Dung lượng</th><th>Cũ nhất</th><th /></tr></thead>
          <tbody>
            {rows.map((r: any) => (
              <tr key={String(r.exam_id)}>
                <td>{r.exam_code || (r.exam_id ? `#${r.exam_id}` : "(dữ liệu cũ, chưa xếp theo kỳ thi)")}</td>
                <td className="num">{r.frames}</td>
                <td className="num">{r.clips}</td>
                <td className="num">{mb(r.bytes)}</td>
                <td>{r.oldest ? fmtTime(r.oldest) : "—"}</td>
                <td>{r.exam_id ? <button className="secondary" onClick={() => { setExamId(String(r.exam_id)); setPreview(null); }}>Chọn</button> : null}</td>
              </tr>
            ))}
            <tr><td><b>Tổng</b></td><td className="num" colSpan={2}>{data.total_files} file</td>
              <td className="num"><b>{mb(data.total_bytes)}</b></td><td colSpan={2} /></tr>
          </tbody>
        </table></div>
      )}
      {!rows.length && data && <Empty icon="checkCircle" title="Chưa có bằng chứng nào trên đĩa" />}

      <h4>Xóa</h4>
      <div className="row">
        <div>
          <label htmlFor="pg-days">Cũ hơn (ngày)</label>
          <input id="pg-days" type="number" min={0} value={days} placeholder={String(data?.retention_days ?? 30)}
            onChange={(e) => { setDays(e.target.value); setPreview(null); }} />
        </div>
        <div>
          <label htmlFor="pg-exam">Mã kỳ thi (số, trống = tất cả)</label>
          <input id="pg-exam" value={examId} placeholder="tất cả"
            onChange={(e) => { setExamId(e.target.value); setPreview(null); }} />
        </div>
      </div>
      <p className="muted">Để trống "cũ hơn" thì dùng hạn lưu mặc định. Đặt <b>0</b> là xóa mọi thứ khớp, kể cả
        bằng chứng vừa ghi hôm nay.</p>
      <p>
        <button className="secondary" disabled={act.busy} onClick={() => preflight()}>Xem trước</button>{" "}
        {preview && (
          <button className="danger" disabled={act.busy || !preview.files} onClick={() => remove()}>
            Xóa {preview.files} file ({mb(preview.bytes)}) — không lấy lại được
          </button>
        )}
      </p>
      {preview && (
        <Alert tone={preview.files ? "warn" : "info"}>
          {preview.files
            ? <>Sẽ xóa <b>{preview.files}</b> file: {preview.frames} khung ảnh, {preview.clips} video,
                tổng <b>{mb(preview.bytes)}</b> — cũ hơn {preview.days} ngày
                {preview.exam_id ? `, chỉ kỳ thi #${preview.exam_id}` : ", mọi kỳ thi"}.</>
            : <>Không có file nào khớp điều kiện này.</>}
        </Alert>
      )}
      <Ok msg={done} />
    </Card>
  );
}
