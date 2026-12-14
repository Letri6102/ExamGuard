/** Chọn kỳ thi cho các trang giám thị; lựa chọn được nhớ giữa các trang trong phiên trình duyệt. */
import { useEffect, useState } from "react";
import { api } from "../api";
import type { ExamSummary } from "../types";

const KEY = "eg_exam";

export function useExamPick(): [number | null, (id: number) => void, ExamSummary[]] {
  const [exams, setExams] = useState<ExamSummary[]>([]);
  const [id, setId] = useState<number | null>(() => Number(sessionStorage.getItem(KEY)) || null);
  useEffect(() => {
    api<ExamSummary[]>("staff", "/api/proctor/exams").then((list) => {
      setExams(list);
      if (list.length && !list.some((e) => e.id === id)) setId(list[0].id);
    }).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const pick = (v: number) => {
    setId(v);
    try { sessionStorage.setItem(KEY, String(v)); } catch { /* chế độ riêng tư: chỉ nhớ trong trang */ }
  };
  return [id, pick, exams];
}

/** Ô chọn kỳ thi gọn, đặt được ở phần đầu trang. */
export function ExamSelect({ id, pick, exams }: { id: number | null; pick: (id: number) => void; exams: ExamSummary[] }) {
  if (!exams.length) return <span className="badge warn">Chưa có kỳ thi đang mở hoặc đã đóng</span>;
  return (
    <select aria-label="Kỳ thi" value={id ?? ""} onChange={(e) => pick(Number(e.target.value))} style={{ minWidth: 260, maxWidth: 420 }}>
      {exams.map((e) => <option key={e.id} value={e.id}>{e.code} · {e.title} ({e.in_progress} đang thi / {e.attempts})</option>)}
    </select>
  );
}
