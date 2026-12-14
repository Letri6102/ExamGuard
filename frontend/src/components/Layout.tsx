/** Khung trang: thanh bên cho giám thị/quản trị, khung giữa màn hình cho trang công khai và thí sinh. */
import { useEffect, useState, type ReactNode } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import { auth } from "../api";
import type { Staff } from "../types";
import Icon, { type IconName } from "./Icon";
import { Alert } from "./ui";

export type { Staff };

/** Người dùng nhân viên đang đăng nhập; chưa đăng nhập thì chuyển về trang đăng nhập. */
export function useStaff(): Staff | null {
  const nav = useNavigate();
  const info = auth.info<Staff>("staff");
  useEffect(() => {
    if (!auth.token("staff") || !info) nav("/staff/login", { replace: true });
  }, [info, nav]);
  return info;
}

type NavItem = { to: string; label: string; icon: IconName; adminOnly?: boolean };
const NAV: { group: string; items: NavItem[] }[] = [
  { group: "Giám sát", items: [
    { to: "/proctor", label: "Theo dõi trực tiếp", icon: "activity" },
    { to: "/proctor/review", label: "Hàng đợi rà soát", icon: "flag" },
    { to: "/proctor/evidence", label: "Kho bằng chứng", icon: "camera" },
  ] },
  { group: "Phân tích", items: [
    { to: "/proctor/metrics", label: "Thống kê", icon: "chart" },
    { to: "/proctor/collusion", label: "Thông đồng", icon: "link" },
    { to: "/proctor/leak", label: "Truy vết lộ đề", icon: "fileSearch", adminOnly: true },
  ] },
  { group: "Hệ thống", items: [
    { to: "/admin", label: "Quản trị", icon: "settings", adminOnly: true },
  ] },
];

export function Brand({ to = "/" }: { to?: string }) {
  return (
    <Link to={to} className="brand" title="Về trang chủ">
      <span className="brand-mark"><Icon name="shieldCheck" size={19} /></span>
      <span>ExamGuard<small>Thi trực tuyến có giám sát</small></span>
    </Link>
  );
}

/**
 * Khung trang nhân viên. Tự kiểm tra đăng nhập (không cần `useStaff` + `if (!staff) return null` ở từng trang);
 * `adminOnly` chặn tài khoản giám thị ngay tại giao diện (server vẫn kiểm tra quyền).
 */
export function StaffLayout({ title, subtitle, actions, adminOnly, children }: {
  title: string; subtitle?: ReactNode; actions?: ReactNode; adminOnly?: boolean; children: ReactNode;
}) {
  const staff = useStaff();
  const nav = useNavigate();
  const { pathname } = useLocation();
  const [open, setOpen] = useState(false);
  useEffect(() => { setOpen(false); }, [pathname]);
  useEffect(() => { document.title = `${title} · ExamGuard`; }, [title]);
  if (!staff) return null;
  const isAdmin = staff.role === "admin";
  const logout = () => { auth.clear("staff"); nav("/staff/login"); };
  const initials = (staff.full_name || staff.username).split(/\s+/).map((w) => w[0]).slice(-2).join("").toUpperCase();

  return (
    <div className="app">
      <aside className={`sidebar ${open ? "open" : ""}`} aria-label="Điều hướng">
        <Brand to={isAdmin ? "/admin" : "/proctor"} />
        {NAV.map(({ group, items }) => {
          const visible = items.filter((i) => !i.adminOnly || isAdmin);
          if (!visible.length) return null;
          return (
            <nav key={group} aria-label={group}>
              <div className="nav-group">{group}</div>
              {visible.map((i) => (
                <NavLink key={i.to} to={i.to} end className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
                  <Icon name={i.icon} size={17} />{i.label}
                </NavLink>
              ))}
            </nav>
          );
        })}
        <div className="sidebar-foot">
          <span className="avatar" aria-hidden>{initials}</span>
          <div className="who"><b>{staff.full_name || staff.username}</b><span>{isAdmin ? "Quản trị viên" : "Giám thị"}</span></div>
          <button onClick={logout} title="Đăng xuất" aria-label="Đăng xuất"><Icon name="logout" size={17} /></button>
        </div>
      </aside>
      <div className={`scrim ${open ? "open" : ""}`} onClick={() => setOpen(false)} />
      <div className="content">
        <div className="mobile-bar">
          <button onClick={() => setOpen(true)} aria-label="Mở menu"><Icon name="menu" /></button>
          <b>ExamGuard</b>
        </div>
        <header className="page-head">
          <div><h1>{title}</h1>{subtitle && <p>{subtitle}</p>}</div>
          {actions && <div className="cluster">{actions}</div>}
        </header>
        <main className="page-body">
          {adminOnly && !isAdmin ? <Alert tone="bad">Trang này chỉ dành cho quản trị viên.</Alert> : children}
        </main>
      </div>
    </div>
  );
}

/** Khung giữa màn hình (trang chủ, đăng nhập, thí sinh trước/sau giờ thi). */
export function CenterLayout({ wide, children }: { wide?: boolean; children: ReactNode }) {
  return (
    <div className="center-shell">
      <Brand />
      <div className={`center-card ${wide ? "wide" : ""}`}>{children}</div>
    </div>
  );
}
