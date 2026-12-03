import { useEffect, useState } from "react";
import { apiBlob, apiDownload } from "../api";

/** Giây trong bài thi, đọc từ tên file `flag<id>_c<đoạn>_<giây>.jpg`. -1 nếu tên không theo mẫu. */
export function frameSecond(name: string): number {
  const m = /_(\d+\.\d\d)\.jpg$/.exec(name);
  return m ? Number(m[1]) : -1;
}

export function mmss(sec: number): string {
  if (sec < 0) return "?";
  return `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
}

/**
 * Lưới khung bằng chứng của một cờ. Không phải video: mỗi ảnh là một khung JPEG 320 px đã pixel hóa mặt
 * ngay trên máy thí sinh, lấy 1 khung/giây trong khoảng ±10 giây quanh sự kiện.
 * Mỗi lần mở đều được ghi `AuditLog` ở phía server.
 */
export function Evidence({ flagId, names, startT }: { flagId: number; names: string[]; startT?: number }) {
  const [urls, setUrls] = useState<string[]>([]);
  const [show, setShow] = useState(false);
  useEffect(() => {
    if (!show) return;
    let alive = true;
    Promise.all(names.map((n) => apiBlob(`/api/proctor/flags/${flagId}/evidence/${encodeURIComponent(n)}`)
      .then(URL.createObjectURL).catch(() => "")))
      .then((u) => alive && setUrls(u));
    return () => { alive = false; };
  }, [show, flagId, names]);
  if (!names.length) return <span className="muted">Không giữ khung bằng chứng.</span>;
  const save = <DownloadZip path={`/api/proctor/flags/${flagId}/evidence.zip`} name={`bangchung_co${flagId}.zip`}
    label="Tải .zip" />;
  if (!show) {
    return (
      <>
        <button className="secondary" onClick={() => setShow(true)}>
          Xem {names.length} khung (mặt đã làm mờ, có ghi nhật ký)
        </button>{" "}
        {save}
      </>
    );
  }
  const t0 = startT ?? -1;
  return (
    <>
      <p>{save}</p>
    <div className="evidence">
      {urls.map((u, i) => {
        if (!u) return null;
        const sec = frameSecond(names[i]);
        const rel = t0 >= 0 && sec >= 0 ? sec - t0 : NaN;
        const tag = Number.isNaN(rel) ? "" : rel < -0.5 ? `−${Math.round(-rel)}s` : rel > 0.5 ? `+${Math.round(rel)}s` : "0s";
        return (
          <figure key={i}>
            <a href={u} target="_blank" rel="noreferrer"><img src={u} alt={`Khung bằng chứng lúc ${mmss(sec)}`} /></a>
            <figcaption>{mmss(sec)}{tag && <span className={rel < -0.5 ? "before" : ""}> · {tag}</span>}</figcaption>
          </figure>
        );
      })}
    </div>
    </>
  );
}

/** Nút tải gói .zip bằng chứng. Mỗi lần tải đều được ghi `AuditLog` ở server. */
export function DownloadZip({ path, name, label }: { path: string; name: string; label: string }) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const go = async () => {
    setBusy(true);
    setErr("");
    try {
      await apiDownload(path, name);
    } catch (e: any) {
      setErr(e.message || "Tải không được");
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <button className="secondary" onClick={go} disabled={busy}>{busy ? "Đang đóng gói…" : label}</button>
      {err && <span className="muted"> {err}</span>}
    </>
  );
}
