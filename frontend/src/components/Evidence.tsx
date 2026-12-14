import { useState } from "react";
import { apiDownload } from "../api";
import EvidencePlayer from "./EvidencePlayer";
import Icon from "./Icon";
import { useAction } from "./ui";

/** Khung ảnh của một cờ: ảnh chỉ tải (và chỉ ghi nhật ký xem) khi giám thị chủ động bấm. Video nằm ở `ClipPlayer`. */
export function Evidence({ flagId, count, startT }: { flagId: number; count: number; startT?: number }) {
  const [show, setShow] = useState(false);
  if (!count) return <span className="muted">Không giữ khung bằng chứng.</span>;
  return (
    <>
      <div className="cluster" style={{ marginBottom: show ? 10 : 0 }}>
        {!show && <button className="secondary sm" onClick={() => setShow(true)}>
          <Icon name="play" size={14} />Xem {count} khung (mờ mặt, có vẽ hộp phát hiện)</button>}
        <DownloadZip path={`/api/proctor/flags/${flagId}/evidence.zip`} name={`bangchung_co${flagId}.zip`} label="Tải .zip" />
      </div>
      {show && <EvidencePlayer flagId={flagId} startT={startT} />}
    </>
  );
}

/** Nút tải gói .zip bằng chứng. Mỗi lần tải đều được ghi `AuditLog` ở server. */
export function DownloadZip({ path, name, label }: { path: string; name: string; label: string }) {
  const act = useAction();
  return (
    <>
      <button className="secondary sm" onClick={() => act.run(() => apiDownload(path, name))} disabled={act.busy}>
        <Icon name="download" size={14} />{act.busy ? "Đang đóng gói…" : label}</button>
      {act.error && <span className="muted">{act.error}</span>}
    </>
  );
}
