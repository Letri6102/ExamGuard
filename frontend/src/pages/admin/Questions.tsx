import { useMemo, useState } from "react";
import { api } from "../../api";
import Icon from "../../components/Icon";
import { Card, Empty, Err, fold, Ok, SearchBox, useAction, useLoad } from "../../components/ui";
import type { Question } from "../../types";

const SAMPLE = `{
  "type": "single",
  "stem": "Tính {{a}} + {{b}} × 2",
  "variants": ["Giá trị của {{a}} + 2·{{b}} là?"],
  "params": {"a": {"min": 1, "max": 20}, "b": {"min": 2, "max": 9}},
  "options": ["{{a + b*2}}", "{{(a+b)*2}}", "{{a*b}}", "{{a+b}}"],
  "answer": ["A"],
  "difficulty": 0, "expected_seconds": 40
}`;
const TYPE_VI: Record<Question["type"], string> = { single: "Một đáp án", multi: "Nhiều đáp án", numeric: "Số", essay: "Tự luận" };

function AddQuestion({ onAdded }: { onAdded: () => void }) {
  const [json, setJson] = useState(SAMPLE);
  const act = useAction();
  const create = () => act.run(async () => {
    await api("staff", "/api/admin/questions", { method: "POST", json: JSON.parse(json) });
    onAdded();
  }, "Đã thêm câu hỏi.");
  const importFile = (f?: File) => f && act.run(async () => {
    const fd = new FormData();
    fd.append("file", f);
    const r = await api("staff", "/api/admin/questions/import", { method: "POST", body: fd });
    act.setMessage(`Đã nhập ${r.created} câu.`);
    onAdded();
  });
  return (
    <Card title="Thêm câu hỏi" subtitle={<>Kiểu: <code>single</code>, <code>multi</code>, <code>numeric</code> (đáp án là biểu thức theo tham số), <code>essay</code>.
      Tham số <code>{"{{a}}"}</code> được sinh ngẫu nhiên cho từng thí sinh; <code>variants</code> là các cách diễn đạt khác.</>}>
      <textarea className="editor" rows={11} value={json} onChange={(e) => setJson(e.target.value)} aria-label="Câu hỏi dạng JSON" spellCheck={false} />
      <div className="toolbar" style={{ marginTop: 12, marginBottom: 0 }}>
        <button onClick={create} disabled={act.busy}><Icon name="plus" size={16} />Thêm câu hỏi</button>
        <span className="muted">hoặc nhập từ file</span>
        <input type="file" accept=".json,.csv" aria-label="Nhập câu hỏi từ file" style={{ maxWidth: 280 }} onChange={(e) => importFile(e.target.files?.[0])} />
      </div>
      <p className="muted">File JSON là danh sách câu hỏi; CSV gồm các cột <code>type,stem,A,B,C,D,answer,difficulty,expected_seconds</code>.</p>
      <Ok msg={act.message} /><Err msg={act.error} />
    </Card>
  );
}

export default function Questions() {
  const { data, error, reload } = useLoad(() => api<Question[]>("staff", "/api/admin/questions"));
  const [q, setQ] = useState("");
  const del = useAction();
  const remove = async (id: number) => {
    if (!confirm(`Xóa câu #${id}?`)) return;
    if (await del.run(() => api("staff", `/api/admin/questions/${id}`, { method: "DELETE" }))) reload();
  };
  const shown = useMemo(() => {
    const needle = fold(q.trim());
    return (data || []).filter((x) => !needle || fold(`${x.id} ${x.bank} ${x.stem}`).includes(needle));
  }, [data, q]);
  return (
    <>
      <AddQuestion onAdded={reload} />
      <Card title="Ngân hàng câu hỏi" subtitle={`${data?.length ?? 0} câu`}>
        <div className="toolbar"><div className="grow"><SearchBox value={q} onChange={setQ} placeholder="Tìm theo nội dung, ngân hàng, số thứ tự…" /></div></div>
        <Err msg={error || del.error} />
        {!shown.length ? <Empty icon="book" title={data?.length ? "Không có câu nào khớp" : "Chưa có câu hỏi"} /> : (
          <div className="table-wrap"><table>
            <thead><tr><th>#</th><th>Kiểu</th><th>Đề</th><th>Phương án / đáp án</th><th>Độ khó</th><th /></tr></thead>
            <tbody>{shown.map((x) => (
              <tr key={x.id}>
                <td className="num">{x.id}</td>
                <td>{TYPE_VI[x.type]}</td>
                <td style={{ maxWidth: 380 }}>{x.stem}{x.variants.length > 0 && <span className="sub">+{x.variants.length} cách diễn đạt</span>}</td>
                <td className="muted" style={{ maxWidth: 320 }}>{x.options.map((o) => `${o.id}. ${o.text}`).join(" · ")}<span className="sub">Đáp án: {JSON.stringify(x.answer)}</span></td>
                <td className="num">{x.difficulty}</td>
                <td><button className="ghost sm" onClick={() => remove(x.id)} aria-label={`Xóa câu ${x.id}`} title="Xóa"><Icon name="trash" size={15} /></button></td>
              </tr>
            ))}</tbody>
          </table></div>
        )}
      </Card>
    </>
  );
}
