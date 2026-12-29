import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, auth, errorText } from "../../api";
import Icon from "../../components/Icon";
import { Alert, Card, Err } from "../../components/ui";
import { getStream, getTracker } from "../../media";

type Check = { key: string; label: string; state: "pending" | "ok" | "warn" | "bad"; note?: string };

function browserInfo(): { ok: boolean; name: string } {
  const brands: { brand: string }[] = (navigator as any).userAgentData?.brands || [];
  const names = brands.map((b) => b.brand).join(", ");
  const chromium = /Chrom|Edge/i.test(names) || /Chrome\/|Edg\//.test(navigator.userAgent);
  return { ok: chromium, name: names || navigator.userAgent.split(" ").slice(-2).join(" ") };
}

export default function Precheck() {
  const nav = useNavigate();
  const video = useRef<HTMLVideoElement>(null);
  const [st, setSt] = useState<any>(null);
  const [checks, setChecks] = useState<Check[]>([]);
  const [err, setErr] = useState("");
  const [level, setLevel] = useState(0);
  const [busy, setBusy] = useState(false);
  const [consent, setConsent] = useState(false);

  const set = (c: Check) => setChecks((prev) => [...prev.filter((x) => x.key !== c.key), c]);

  const loadState = async () => {
    const s = await api("candidate", "/api/exam/state");
    if (s.attempt.status === "in_progress") nav("/exam/take", { replace: true });
    if (s.attempt.status === "submitted") nav("/exam/done", { replace: true });
    setSt(s);
    return s;
  };

  useEffect(() => {
    if (!auth.token("candidate")) { nav("/exam/login"); return; }
    let audioCtx: AudioContext | null = null;
    let raf = 0;
    (async () => {
      try {
        await loadState();
      } catch (e) {
        setErr(errorText(e));
        return;
      }
      const b = browserInfo();
      set({ key: "browser", label: "Trình duyệt", state: b.ok ? "ok" : "warn",
        note: b.ok ? b.name : "Nên dùng Chrome hoặc Edge bản mới (một số kiểm tra chỉ chạy trên Chromium)." });
      const t0 = performance.now();
      try {
        await api(null, "/api/health");
        const ms = Math.round(performance.now() - t0);
        set({ key: "net", label: "Kết nối máy chủ", state: ms < 800 ? "ok" : "warn", note: `${ms} ms` });
      } catch {
        set({ key: "net", label: "Kết nối máy chủ", state: "bad", note: "Không kết nối được" });
      }
      const scr: any = window.screen;
      if (typeof scr.isExtended === "boolean") {
        set({ key: "screen", label: "Màn hình", state: scr.isExtended ? "warn" : "ok",
          note: scr.isExtended ? "Phát hiện màn hình mở rộng: hãy tháo màn hình phụ trước khi thi (không bắt buộc, nhưng sẽ được ghi nhận)." : "Một màn hình" });
      } else set({ key: "screen", label: "Màn hình", state: "warn", note: "Trình duyệt không cho kiểm tra màn hình phụ." });
      set({ key: "fs", label: "Toàn màn hình", state: document.fullscreenEnabled ? "ok" : "warn",
        note: document.fullscreenEnabled ? "Hỗ trợ" : "Không hỗ trợ" });
      let stream: MediaStream;
      try {
        stream = await getStream();
        if (video.current) { video.current.srcObject = stream; await video.current.play().catch(() => {}); }
        set({ key: "cam", label: "Camera", state: stream.getVideoTracks().length ? "ok" : "bad",
          note: stream.getVideoTracks()[0]?.label || "" });
        const hasMic = stream.getAudioTracks().length > 0;
        set({ key: "mic", label: "Micro", state: hasMic ? "ok" : "warn", note: hasMic ? "Nói thử để thấy mức âm thanh" : "Không có micro" });
        if (hasMic) {
          audioCtx = new AudioContext();
          const an = audioCtx.createAnalyser();
          audioCtx.createMediaStreamSource(stream).connect(an);
          const buf = new Float32Array(an.fftSize);
          const tick = () => {
            an.getFloatTimeDomainData(buf);
            setLevel(Math.sqrt(buf.reduce((s, x) => s + x * x, 0) / buf.length));
            raf = requestAnimationFrame(tick);
          };
          tick();
        }
      } catch (e) {
        set({ key: "cam", label: "Camera / micro", state: "bad", note: "Chưa cấp quyền camera/micro: " + errorText(e) });
        return;
      }
      set({ key: "face", label: "Nhận diện khuôn mặt trên máy", state: "pending", note: "Đang tải mô hình…" });
      try {
        const tracker = await getTracker();
        await new Promise((r) => setTimeout(r, 800));
        const ms = tracker.benchmark(video.current!, 5);
        const faces = tracker.detect(video.current!);
        set({ key: "face", label: "Nhận diện khuôn mặt trên máy", state: faces.length === 1 ? "ok" : "warn",
          note: faces.length === 1 ? `1 khuôn mặt · ${ms.toFixed(1)} ms/lần` : `${faces.length} khuôn mặt — hãy ngồi một mình, đủ sáng, nhìn vào camera` });
        const d = await api("candidate", "/api/exam/device", { method: "POST", json: {
          cores: navigator.hardwareConcurrency || 0, memory_gb: (navigator as any).deviceMemory || 0, face_ms: ms,
          user_agent: navigator.userAgent.slice(0, 400), screen: { w: screen.width, h: screen.height, dpr: devicePixelRatio },
          extended_screen: typeof scr.isExtended === "boolean" ? scr.isExtended : null,
        } });
        set({ key: "tier", label: "Hạng máy", state: "ok", note: { low: "Máy yếu: giám sát chạy ở chế độ nhẹ", mid: "Trung bình", high: "Mạnh" }[d.tier as string] });
      } catch (e) {
        set({ key: "face", label: "Nhận diện khuôn mặt trên máy", state: "bad", note: "Không tải được mô hình: " + errorText(e) });
      }
    })();
    return () => { cancelAnimationFrame(raf); audioCtx?.close(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const order = ["browser", "net", "cam", "mic", "face", "tier", "screen", "fs"];
  const sorted = [...checks].sort((a, b) => order.indexOf(a.key) - order.indexOf(b.key));
  const blocking = checks.some((c) => c.state === "bad" && ["cam", "net", "face"].includes(c.key)) || !checks.find((c) => c.key === "face" && c.state !== "pending");
  const fr = st?.facereg;
  const verified = st?.attempt.status === "verified";

  const goFaceReg = () => { window.location.href = fr.checkin_url; };
  const skip = async () => { try { await api("candidate", "/api/exam/facereg/skip", { method: "POST" }); await loadState(); } catch (e) { setErr(errorText(e)); } };
  const refresh = async () => { try { await api("candidate", "/api/exam/facereg/refresh", { method: "POST" }); await loadState(); } catch (e) { setErr(errorText(e)); } };
  const start = async () => {
    setBusy(true);
    try {
      await api("candidate", "/api/exam/start", { method: "POST", json: { consent_recording: consent } });
      nav("/exam/take");
    } catch (e) {
      setErr(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const devicesOk = !blocking;
  const needConsent = Boolean(st?.recording?.required && !st?.recording?.consented);
  const STATE_ICON = { ok: "check", warn: "alert", bad: "x", pending: "loader" } as const;
  const steps: [string, boolean, boolean][] = [
    ["Kiểm tra thiết bị", devicesOk, !devicesOk],
    ["Xác thực khuôn mặt", verified, devicesOk && !verified],
    ["Bắt đầu làm bài", false, devicesOk && verified],
  ];

  return (
    <div className="center-shell" style={{ justifyContent: "flex-start" }}>
      <div className="precheck" style={{ width: "100%" }}>
        <div className="precheck-head">
          <div>
            <h1>{st ? st.exam.title : "Kiểm tra trước giờ thi"}</h1>
            {st && <p className="muted" style={{ margin: "4px 0 0" }}>
              <b style={{ color: "var(--ink)" }}>{st.candidate.full_name}</b> · SBD {st.candidate.code} · Mã kỳ thi {st.exam.code} ·
              {" "}{st.exam.total_questions} câu · {st.exam.duration_minutes} phút</p>}
          </div>
          <div className="steps">
            {steps.map(([label, done, active], i) => (
              <span key={label} className={`step ${done ? "done" : ""} ${active ? "active" : ""}`}>
                <i>{done ? <Icon name="check" size={12} /> : i + 1}</i>{label}</span>
            ))}
          </div>
        </div>
        <Err msg={err} />
        <div className="grid2">
          <Card title="Camera và micro" subtitle="Ngồi một mình, đủ sáng, nhìn thẳng vào camera.">
            <div className="cam-wrap"><video ref={video} className="cam-preview" muted playsInline /></div>
            <label>Mức âm thanh micro</label>
            <div className="level" role="meter" aria-label="Mức âm thanh micro" aria-valuemin={0} aria-valuemax={100}
              aria-valuenow={Math.round(Math.min(1, level / 0.2) * 100)}>
              <span style={{ width: `${Math.min(1, level / 0.2) * 100}%` }} /></div>
          </Card>
          <Card title="Kiểm tra thiết bị" subtitle={devicesOk ? "Thiết bị sẵn sàng." : "Đang kiểm tra hoặc có mục cần xử lý."}>
            <ul className="checklist">
              {sorted.map((c) => (
                <li key={c.key}>
                  <span className={`check-dot ${c.state}`}><Icon name={STATE_ICON[c.state]} size={14} /></span>
                  <div><b>{c.label}</b><div className="muted">{c.note}</div></div>
                </li>
              ))}
            </ul>
          </Card>
        </div>
        <Card title="Xác thực khuôn mặt">
          {!st ? null : verified ? (
            <Alert tone="ok">Đã xác thực {st.attempt.facereg_status === "SKIPPED" ? "(kỳ thi không yêu cầu xác thực khuôn mặt)" : "khuôn mặt với ảnh đăng ký"}.</Alert>
          ) : st.attempt.facereg_status === "REVIEW" ? (
            <><Alert tone="warn">Kết quả cần giám thị duyệt. Vui lòng chờ rồi bấm kiểm tra lại.</Alert><button onClick={refresh}>Kiểm tra lại</button></>
          ) : st.attempt.facereg_status === "REJECT" ? (
            <Alert tone="bad">Xác thực không thành công. Hãy liên hệ giám thị.</Alert>
          ) : fr.required && fr.enabled ? (
            <><p>Bạn sẽ được chuyển sang trang FaceReg để so khớp khuôn mặt với ảnh 4x6 (làm theo hướng dẫn quay đầu), rồi tự động quay lại đây.</p>
              <button onClick={goFaceReg} disabled={blocking}><Icon name="camera" size={16} />Xác thực khuôn mặt</button></>
          ) : fr.required ? (
            <Alert tone="bad">Kỳ thi yêu cầu xác thực khuôn mặt nhưng máy chủ chưa cấu hình FaceReg. Liên hệ giám thị.</Alert>
          ) : (
            <><p className="muted">Kỳ thi này không bắt buộc xác thực khuôn mặt.</p>
              <button className="secondary" onClick={skip} disabled={blocking}>Tiếp tục không xác thực</button></>
          )}
        </Card>
        <Card title="Khi làm bài">
          <ul className="rules">
            <li>Bài thi ở chế độ toàn màn hình, hiển thị từng câu. Không dán nội dung, không sao chép đề.</li>
            <li>Rời tab, thoát toàn màn hình, có người khác, có tiếng nói… đều được <b>ghi nhận</b> để giám thị xem xét (không tự khóa bài).</li>
            <li>Mất mạng: cứ tiếp tục làm, bài làm được lưu trên máy và tự gửi lại khi có mạng.</li>
            <li>Máy gửi ảnh chụp từ camera (có khuôn mặt rõ) định kỳ và khi có sự kiện; ảnh được lưu làm bằng chứng khi bị gắn cờ.</li>
            {needConsent && <li>Máy ghi hình và ghi âm liên tục nhưng <b>chỉ giữ 15 giây gần nhất trên máy</b>; khi có sự kiện
              (không nhìn vào màn hình, không thấy mặt, rời cửa sổ thi, có người khác, có tiếng nói…) máy gửi đoạn clip
              khoảng 20 giây quanh lúc đó. Clip chỉ được lưu khi bị gắn cờ, chỉ cán bộ coi thi được xem, mỗi lần xem đều ghi nhật ký.</li>}
          </ul>
          {needConsent && (
            <label className="consent">
              <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
              <span>Tôi đồng ý cho hệ thống <b>ghi hình và ghi âm</b> các đoạn clip làm bằng chứng như mô tả ở trên.
                <span className="muted"> Bắt buộc với kỳ thi này.</span></span>
            </label>
          )}
          <div style={{ marginTop: 16 }}>
            <button onClick={start} disabled={!verified || busy || blocking || (needConsent && !consent)}><Icon name="play" size={15} />{busy ? "Đang bắt đầu…" : "Bắt đầu làm bài"}</button>
          </div>
        </Card>
      </div>
    </div>
  );
}
