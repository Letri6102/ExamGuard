/** Hàm thuần của trang thử camera: danh sách tình huống và cách tính tỉ lệ phát hiện (test ở tests/measure.test.ts). */

/** Ngưỡng của các luật vật thể trong backend/app/services/risk.py. */
export const RULE_CONF = 0.5;
export const LOW_CONF = 0.25;

export type Signals = Record<string, number>; // mã -> độ tin 0..1 (tín hiệu khuôn mặt chỉ có 0 hoặc 1)

export const SIGNALS: { key: string; label: string; kind: "object" | "face" }[] = [
  { key: "obj_phone", label: "Điện thoại", kind: "object" },
  { key: "obj_headphone", label: "Tai nghe", kind: "object" },
  { key: "obj_book", label: "Sách / giấy", kind: "object" },
  { key: "obj_screen", label: "Màn hình / laptop phụ", kind: "object" },
  { key: "obj_person_extra", label: "Người thứ hai (thân người)", kind: "object" },
  { key: "multi_face", label: "Từ 2 khuôn mặt", kind: "face" },
  { key: "no_face", label: "Không thấy mặt", kind: "face" },
  { key: "head_away", label: "Quay đầu khỏi màn hình", kind: "face" },
];

/** "" = ngồi bình thường, không có gì: chỉ để đếm báo nhầm. */
export const CLEAN = "";

export type Row = {
  target: string;
  frames: number;
  hit: number;       // tỉ lệ khung vượt ngưỡng luật
  hitLow: number;    // tỉ lệ khung vượt 0,25
  max: number;
  others: { key: string; rate: number }[]; // tín hiệu KHÁC tình huống đang thử mà vẫn vượt ngưỡng luật
};

export function summarize(target: string, frames: Signals[]): Row {
  const n = frames.length || 1;
  const rate = (key: string, th: number) => frames.filter((f) => (f[key] ?? 0) >= th).length / n;
  return {
    target,
    frames: frames.length,
    hit: target ? rate(target, RULE_CONF) : 0,
    hitLow: target ? rate(target, LOW_CONF) : 0,
    max: target ? frames.reduce((m, f) => Math.max(m, f[target] ?? 0), 0) : 0,
    others: SIGNALS.filter((s) => s.key !== target).map((s) => ({ key: s.key, rate: rate(s.key, RULE_CONF) }))
      .filter((o) => o.rate > 0).sort((a, b) => b.rate - a.rate),
  };
}

/** Số lần mỗi giây, tính từ các mốc thời gian (ms) trong cửa sổ gần nhất. */
export function ratePerSecond(stamps: number[], now: number, spanMs = 2000): number {
  const recent = stamps.filter((t) => now - t <= spanMs);
  return recent.length < 2 ? 0 : ((recent.length - 1) * 1000) / (recent[recent.length - 1] - recent[0]);
}
