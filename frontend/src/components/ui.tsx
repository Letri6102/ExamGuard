/** Hook và thành phần giao diện dùng chung cho mọi trang. */
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { errorText } from "../api";
import Icon, { type IconName } from "./Icon";

// ------------------------------------------------------------------ hook

/** Gọi API khi mount (và khi `deps` đổi); trả dữ liệu, lỗi, trạng thái tải và hàm tải lại. */
export function useLoad<T>(fn: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const reload = useCallback(async () => {
    setLoading(true);
    try {
      setData(await fn());
      setError("");
    } catch (e) {
      setError(errorText(e));
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  useEffect(() => { reload(); }, [reload]);
  return { data, error, loading, reload, setData };
}

/**
 * Chạy một thao tác (gửi form, bấm nút) và giữ trạng thái đang chạy / lỗi / thông báo thành công,
 * thay cho cặp try/catch + setErr + setMsg lặp lại ở từng trang.
 */
export function useAction() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const run = useCallback(async (fn: () => Promise<unknown>, ok = ""): Promise<boolean> => {
    setBusy(true);
    setError("");
    try {
      await fn();
      setMessage(ok);
      return true;
    } catch (e) {
      setError(errorText(e));
      setMessage("");
      return false;
    } finally {
      setBusy(false);
    }
  }, []);
  return { run, busy, error, message, setError, setMessage };
}

// ------------------------------------------------------------------ thành phần

type Tone = "ok" | "warn" | "bad" | "info";
const TONE_ICON: Record<Tone, IconName> = { ok: "checkCircle", warn: "alert", bad: "alert", info: "info" };

export function Alert({ tone = "info", children }: { tone?: Tone; children: ReactNode }) {
  return <div className={`alert ${tone}`} role={tone === "bad" ? "alert" : undefined}><Icon name={TONE_ICON[tone]} size={16} /><div>{children}</div></div>;
}

/** Hộp lỗi (không hiện gì khi chuỗi rỗng). */
export function Err({ msg }: { msg: string }) {
  return msg ? <Alert tone="bad">{msg}</Alert> : null;
}

/** Hộp thông báo thành công (không hiện gì khi chuỗi rỗng). */
export function Ok({ msg }: { msg: string }) {
  return msg ? <Alert tone="ok">{msg}</Alert> : null;
}

export function Card({ title, subtitle, actions, children, className = "" }: {
  title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <div className="card-head">
          <div>{title && <h2>{title}</h2>}{subtitle && <p>{subtitle}</p>}</div>
          {actions && <div className="cluster">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function Badge({ tone, dot, live, children }: { tone?: Tone; dot?: boolean; live?: boolean; children: ReactNode }) {
  return <span className={`badge ${tone ?? ""} ${live ? "live" : ""}`}>{(dot || live) && <span className="dot" />}{children}</span>;
}

export function StatCard({ label, value, hint, icon, tone, small, children }: {
  label: string; value?: ReactNode; hint?: ReactNode; icon: IconName; tone?: Tone; small?: boolean; children?: ReactNode;
}) {
  return (
    <div className={`stat ${tone ?? ""}`}>
      <div className="stat-icon"><Icon name={icon} size={19} /></div>
      <div style={{ minWidth: 0, flex: 1 }}>
        <div className="stat-label">{label}</div>
        {value !== undefined && <div className={`stat-value ${small ? "sm" : ""}`}>{value}</div>}
        {children}
        {hint && <div className="stat-hint">{hint}</div>}
      </div>
    </div>
  );
}

export function Empty({ icon = "list", title, children }: { icon?: IconName; title: string; children?: ReactNode }) {
  return <div className="empty"><Icon name={icon} size={36} /><b>{title}</b>{children && <div className="muted">{children}</div>}</div>;
}

export function Tabs<K extends string>({ tabs, active, onChange }: {
  tabs: { key: K; label: string; icon?: IconName; count?: number }[]; active: K; onChange: (k: K) => void;
}) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((t) => (
        <button key={t.key} role="tab" aria-selected={active === t.key} className={active === t.key ? "active" : ""} onClick={() => onChange(t.key)}>
          {t.icon && <Icon name={t.icon} size={16} />}{t.label}{t.count !== undefined && <span className="count">{t.count}</span>}
        </button>
      ))}
    </div>
  );
}

/** Ô nhập có nhãn. */
export function Field({ label, id, children }: { label: string; id?: string; children: ReactNode }) {
  return <div><label htmlFor={id}>{label}</label>{children}</div>;
}

export function SearchBox({ value, onChange, placeholder = "Tìm kiếm…" }: { value: string; onChange: (v: string) => void; placeholder?: string }) {
  return (
    <div className="input-icon">
      <Icon name="search" size={16} />
      <input type="search" value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} aria-label={placeholder} />
    </div>
  );
}

export function RiskBar({ value, threshold = 60 }: { value: number; threshold?: number }) {
  const color = value >= threshold ? "var(--bad)" : value >= threshold * 0.6 ? "var(--warn)" : "var(--ok)";
  return (
    <div className="risk">
      <div className="risk-bar"><span style={{ width: `${Math.min(100, value)}%`, background: color }} /></div>
      <b>{Math.round(value)}</b>
    </div>
  );
}

export const STATUS_VI: Record<string, string> = {
  precheck: "Kiểm tra thiết bị", verified: "Đã xác thực", in_progress: "Đang làm bài", submitted: "Đã nộp",
  open: "Đang mở", confirmed: "Xác nhận", dismissed: "Bác cờ", draft: "Nháp", closed: "Đã đóng",
};

const STATUS_TONE: Record<string, Tone | undefined> = {
  in_progress: "info", submitted: "ok", verified: "ok", open: "ok", confirmed: "bad", draft: undefined, closed: undefined,
};

/** Nhãn trạng thái tiếng Việt có màu. */
export function StatusBadge({ status }: { status: string }) {
  return <Badge tone={STATUS_TONE[status]} dot>{STATUS_VI[status] || status}</Badge>;
}

/** Bỏ dấu tiếng Việt + chữ thường, để ô tìm kiếm khớp "nguyen" với "Nguyễn". */
export function fold(s: string): string {
  return s.normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/g, "d").replace(/Đ/g, "D").toLowerCase();
}

/** Đường dẫn phân cấp (Hồ sơ bằng chứng / Kỳ thi / Thí sinh); phần tử cuối là trang hiện tại. */
export function Breadcrumbs({ items }: { items: { label: string; to?: string }[] }) {
  return (
    <nav className="crumbs" aria-label="Đường dẫn">
      {items.map((it, i) => (
        <span key={i}>{i > 0 && <span className="sep">/</span>}{it.to ? <Link to={it.to}>{it.label}</Link> : <b aria-current="page">{it.label}</b>}</span>
      ))}
    </nav>
  );
}
