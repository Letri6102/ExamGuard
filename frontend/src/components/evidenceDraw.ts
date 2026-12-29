/** Vẽ hộp phát hiện lên bằng chứng — dùng chung cho trình xem chuỗi ảnh và trình phát clip. */

export type Detection = { group: string; label: string; conf: number; box: [number, number, number, number] };

export const GROUP_STYLE: Record<string, { label: string; color: string }> = {
  obj_phone: { label: "Điện thoại", color: "#ef4444" },
  obj_book: { label: "Sách / tài liệu", color: "#f59e0b" },
  obj_headphone: { label: "Tai nghe", color: "#a855f7" },
  obj_person_extra: { label: "Người", color: "#3b82f6" },
  obj_screen: { label: "Màn hình phụ", color: "#06b6d4" },
};
export const FACE_COLOR = "#22c55e";

/** Lý do máy thí sinh chụp/ghi (monitor.ts `evidence(why)`) hoặc server yêu cầu (pipeline `_clip_requests`). */
export const WHY_VI: Record<string, string> = {
  no_face: "Không thấy khuôn mặt", multi_face: "Nhiều khuôn mặt", head_away: "Quay đầu khỏi màn hình",
  return: "Quay lại sau khi rời tab/cửa sổ", speech: "Có tiếng nói", sample: "Khung mẫu ngẫu nhiên",
  submit: "Đoạn cuối trước khi nộp bài",
  FLAGGED: "Bị gắn cờ", PHONE: "Thấy điện thoại", PERSON_EXTRA: "Có người thứ hai", HEADPHONE: "Thấy tai nghe",
  BOOK: "Thấy sách / tài liệu", SCREEN: "Thấy màn hình phụ", server: "Server yêu cầu",
};

export const whyLabel = (why: string) => WHY_VI[why] || why || "Không rõ lý do";

/**
 * Vẽ hộp khuôn mặt (nét đứt, nhãn dưới hộp) và hộp vật thể (nét liền, nhãn trên hộp) lên ctx đã đặt theo đơn vị CSS.
 * Tọa độ hộp chuẩn hóa 0..1: mặt [x, y, w, h], vật thể [x1, y1, x2, y2].
 */
export function drawBoxes(ctx: CanvasRenderingContext2D, cssW: number, cssH: number, faces: number[][], detections: Detection[],
                          showObjects = true, showFaces = true) {
  ctx.font = "600 12px system-ui, sans-serif";
  ctx.textBaseline = "top";
  const tag = (x: number, y: number, text: string, color: string, below = false) => {
    const w = ctx.measureText(text).width + 8;
    const ty = below ? Math.min(y, cssH - 18) : y - 18 >= 0 ? y - 18 : y;
    ctx.fillStyle = color;
    ctx.fillRect(x, ty, w, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x + 4, ty + 3);
  };
  if (showFaces) {
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = FACE_COLOR;
    ctx.lineWidth = 2;
    for (const [x, y, w, h] of faces) ctx.strokeRect(x * cssW, y * cssH, w * cssW, h * cssH);
    ctx.setLineDash([]);
    faces.forEach(([x, y, , h], i) => tag(x * cssW, (y + h) * cssH, faces.length > 1 ? `Khuôn mặt ${i + 1}` : "Khuôn mặt", FACE_COLOR, true));
  }
  if (showObjects) {
    for (const d of detections) {
      const st = GROUP_STYLE[d.group] || { label: d.label, color: "#64748b" };
      const [x1, y1, x2, y2] = d.box;
      ctx.strokeStyle = st.color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1 * cssW, y1 * cssH, (x2 - x1) * cssW, (y2 - y1) * cssH);
      tag(x1 * cssW, y1 * cssH, `${st.label} ${Math.round(d.conf * 100)}%`, st.color);
    }
  }
}
