/** Nhãn tiếng Việt cho sự kiện phiên thi (dòng thời gian giám thị, hồ sơ bằng chứng). */
import { WARNINGS, type WarningCode } from "../monitor/warnings";

export const EV_VI: Record<string, string> = { tab_hidden: "Rời tab", tab_visible: "Quay lại tab", window_blur: "Mất focus cửa sổ",
  window_focus: "Quay lại cửa sổ", fullscreen_exit: "Thoát toàn màn hình", fullscreen_enter: "Vào lại toàn màn hình",
  paste_blocked: "Chặn dán", copy_blocked: "Chặn sao chép", screenshot: "Chụp màn hình", drop_blocked: "Chặn kéo thả",
  screen_change: "Đổi cấu hình màn hình", burst: "Chụp chùm khung", q_view: "Xem câu", warning: "Đã cảnh báo thí sinh",
  warning_ack: "Thí sinh bấm \"Tôi đã hiểu\"", proctor_warning: "Giám thị gửi cảnh báo" };
const SCREENSHOT_VI: Record<string, string> = { printscreen: "phím PrintScreen",
  modifier_combo: "Cmd/Win + Shift nhấn rồi thả (chụp toàn màn hình trên Mac)", region_overlay: "lớp chọn vùng chụp hiện lên" };

/** Sự kiện được coi là hành vi bị ghi nhận (khớp RECORDED_EVENTS ở backend/app/routers/proctor.py). */
export const RECORDED_EVENTS = ["tab_hidden", "window_blur", "fullscreen_exit", "paste_blocked", "copy_blocked", "drop_blocked",
  "screenshot", "screen_change", "warning", "proctor_warning"];

export function eventDetail(kind: string, d: any): string {
  if (kind === "warning" || kind === "warning_ack") {
    const title = WARNINGS[d?.code as WarningCode]?.title ?? d?.code;
    if (kind === "warning_ack") return title;
    return `${title}${d?.text ? `: "${d.text}"` : ""} (lần ${d?.n ?? "?"}, ${d?.mode === "modal" ? "hộp thoại" : "thông báo"})`;
  }
  if (kind === "screenshot") return d?.method === "shortcut" ? `phím tắt ${d?.key ?? ""}`.trim() : SCREENSHOT_VI[d?.method] || "";
  if (kind === "proctor_warning") return `"${d?.text}" · ${d?.by} · ${d?.delivered ? "đã tới màn hình thí sinh" : "thí sinh không kết nối"}`;
  return JSON.stringify(d) === "{}" ? "" : JSON.stringify(d);
}

