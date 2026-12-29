import { apiDownload } from "../api";
import Icon from "./Icon";
import { useAction } from "./ui";

/** Nút tải gói .zip bằng chứng (ảnh + clip). Mỗi lần tải đều được ghi `AuditLog` ở server. */
export default function DownloadZip({ path, name, label = "Tải .zip" }: { path: string; name: string; label?: string }) {
  const act = useAction();
  return (
    <>
      <button className="secondary sm" onClick={() => act.run(() => apiDownload(path, name))} disabled={act.busy}>
        <Icon name="download" size={14} />{act.busy ? "Đang đóng gói…" : label}</button>
      {act.error && <span className="muted">{act.error}</span>}
    </>
  );
}
