/** Bảng bật/tắt tính năng AI của một kỳ thi. Danh mục (nhãn, mô tả, mặc định) lấy từ server: services/ai_features.py. */
import { useState } from "react";
import { api } from "../api";
import { Err, useAction, useLoad } from "./ui";

export type AiFeatureInfo = { key: string; label: string; description: string; default: boolean };
export type AiFeatureValues = Record<string, boolean>;

export function useAiFeatureCatalog() {
  return useLoad<AiFeatureInfo[]>(() => api("staff", "/api/admin/ai-features"));
}

export function defaultsOf(catalog: AiFeatureInfo[]): AiFeatureValues {
  return Object.fromEntries(catalog.map((f) => [f.key, f.default]));
}

/** Danh sách công tắc. `onToggle` có thể trả Promise: công tắc khóa tới khi lưu xong, lỗi thì giữ nguyên trạng thái. */
export function AiFeatureSwitches({ catalog, values, onToggle, note }: {
  catalog: AiFeatureInfo[]; values: AiFeatureValues; onToggle: (key: string, on: boolean) => Promise<void> | void; note?: string;
}) {
  const [busy, setBusy] = useState<string | null>(null);
  const act = useAction();
  const flip = async (key: string, on: boolean) => {
    setBusy(key);
    await act.run(async () => onToggle(key, on));
    setBusy(null);
  };
  const enabled = catalog.filter((f) => values[f.key] ?? f.default).length;
  return (
    <>
      <p className="muted" style={{ marginTop: 0 }}><b style={{ color: "var(--ink)" }}>{enabled}/{catalog.length}</b> tính năng đang bật{note ? ` · ${note}` : ""}</p>
      <div className="feature-list">
        {catalog.map((f) => {
          const on = values[f.key] ?? f.default;
          const id = `ai-${f.key}`;
          return (
            <div className="feature-item" key={f.key}>
              <div className="feature-text">
                <div className="feature-label" id={id}>{f.label}</div>
                <div className="feature-desc">{f.description}</div>
              </div>
              <button type="button" role="switch" className="switch" aria-checked={on} aria-labelledby={id}
                disabled={busy === f.key} onClick={() => flip(f.key, !on)} />
            </div>
          );
        })}
      </div>
      <Err msg={act.error} />
    </>
  );
}
