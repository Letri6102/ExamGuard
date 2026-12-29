export type Role = "staff" | "candidate";

const KEY: Record<Role, string> = { staff: "eg_staff", candidate: "eg_candidate" };

function read(key: string): string {
  try {
    return sessionStorage.getItem(key) || "";
  } catch {
    return "";
  }
}

export const auth = {
  token: (r: Role) => read(KEY[r]),
  set(r: Role, token: string, extra?: unknown) {
    try {
      sessionStorage.setItem(KEY[r], token);
      if (extra !== undefined) sessionStorage.setItem(KEY[r] + "_info", JSON.stringify(extra));
    } catch {
      /* chế độ riêng tư: chỉ giữ trong bộ nhớ */
    }
  },
  info<T>(r: Role): T | null {
    try {
      return JSON.parse(read(KEY[r] + "_info") || "null");
    } catch {
      return null;
    }
  },
  clear(r: Role) {
    try {
      sessionStorage.removeItem(KEY[r]);
      sessionStorage.removeItem(KEY[r] + "_info");
    } catch {
      /* bỏ qua */
    }
  },
};

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

export async function api<T = any>(role: Role | null, path: string, opts: RequestInit & { json?: unknown } = {}): Promise<T> {
  const headers = new Headers(opts.headers);
  if (role) headers.set("Authorization", "Bearer " + auth.token(role));
  let body = opts.body;
  if (opts.json !== undefined) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(opts.json);
  }
  let res: Response;
  try {
    res = await fetch(path, { ...opts, headers, body });
  } catch {
    throw new ApiError("Mất kết nối tới máy chủ.", 0);
  }
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const detail = typeof data === "object" && data ? (data as any).detail : data;
    const msg = typeof detail === "string" ? detail : Array.isArray(detail) ? validationText(detail) : "";
    throw new ApiError(msg || `Lỗi ${res.status}`, res.status);
  }
  return data as T;
}

// Tên trường trong lỗi kiểm tra dữ liệu (422) của FastAPI -> nhãn tiếng Việt như trên form
const FIELD_VI: Record<string, string> = {
  code: "Mã kỳ thi", title: "Tên kỳ thi", duration_minutes: "Thời gian (phút)", per_question_seconds: "Giới hạn mỗi câu (giây)",
  username: "Tên đăng nhập", password: "Mật khẩu", role: "Vai trò", stem: "Đề bài", type: "Kiểu câu hỏi", status: "Trạng thái",
  exam_code: "Mã kỳ thi", candidate_code: "Số báo danh", access_code: "Mã dự thi", message: "Nội dung cảnh báo", text: "Nội dung",
};

type PydanticError = { type?: string; loc?: (string | number)[]; msg?: string; ctx?: Record<string, unknown> };

/** Lỗi 422 của FastAPI là danh sách {loc, type, ctx}: đổi thành câu đọc được, nêu đúng trường sai. */
function validationText(errors: PydanticError[]): string {
  return errors.map((e) => {
    const key = String(e.loc?.[e.loc.length - 1] ?? "");
    const field = FIELD_VI[key] || key || "Dữ liệu";
    const c = e.ctx || {};
    const why: Record<string, string> = {
      missing: "là bắt buộc",
      string_pattern_mismatch: key === "code" || key === "username"
        ? "chỉ được dùng chữ không dấu, số và các ký tự _ . - (không dấu cách)" : "không đúng định dạng",
      string_too_short: `cần ít nhất ${c.min_length} ký tự`,
      string_too_long: `tối đa ${c.max_length} ký tự`,
      greater_than_equal: `phải từ ${c.ge} trở lên`,
      less_than_equal: `tối đa ${c.le}`,
      int_parsing: "phải là số nguyên",
      float_parsing: "phải là số",
    };
    return `${field}: ${why[e.type || ""] || e.msg || "không hợp lệ"}`;
  }).join(" · ");
}

/** Tải file (CSV, ảnh bằng chứng) có kèm token. */
export async function apiBlob(path: string): Promise<Blob> {
  const res = await fetch(path, { headers: { Authorization: "Bearer " + auth.token("staff") } });
  if (!res.ok) throw new ApiError(`Lỗi ${res.status}`, res.status);
  return res.blob();
}

/** Tải một file từ API (kèm token) rồi lưu xuống máy. Trả về tên file đã lưu. */
export async function apiDownload(path: string, fallbackName: string): Promise<string> {
  const res = await fetch(path, { headers: { Authorization: "Bearer " + auth.token("staff") } });
  if (!res.ok) throw new ApiError(`Lỗi ${res.status}`, res.status);
  const cd = res.headers.get("Content-Disposition") || "";
  const name = /filename="([^"]+)"/.exec(cd)?.[1] || fallbackName;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return name;
}

export function wsUrl(path: string): string {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${location.host}${path}`;
}

export const fmtTime = (t?: number | null) => (t ? new Date(t * 1000).toLocaleString("vi-VN") : "–");
export const fmtSec = (s: number) => {
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return (h ? h + ":" + String(m).padStart(2, "0") : String(m)) + ":" + String(s % 60).padStart(2, "0");
};

/** Thông điệp lỗi đọc được từ một ngoại lệ bất kỳ. */
export function errorText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

/** Tải một file (CSV, ...) có kèm token rồi lưu xuống máy với tên cho trước. */
export async function downloadFile(path: string, filename: string): Promise<void> {
  const url = URL.createObjectURL(await apiBlob(path));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
