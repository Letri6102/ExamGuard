# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Toàn bộ mã nguồn, chú thích, chuỗi giao diện và tài liệu của repo này viết bằng **tiếng Việt**. Giữ nguyên quy ước đó khi
thêm mã mới (chú thích/docstring tiếng Việt, thuật ngữ kỹ thuật giữ tiếng Anh).

`README.md` là tài liệu chính cho người dùng (cài đặt, luồng xử lý, đối chiếu kế hoạch). File này chỉ ghi những điều
cần đọc nhiều file mới hiểu.

## Lệnh thường dùng

Backend (Python 3.10/3.11, chạy trong `backend/`):

```powershell
python -m venv .venv ; .venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
```
```powershell
.venv\Scripts\python -m app.seed_demo      # kỳ thi DEMO01, 12 câu, 5 thí sinh, tài khoản giám thị
```
```powershell
.venv\Scripts\uvicorn app.main:app --port 8100
```
```powershell
.venv\Scripts\python -m pytest -q
```
```powershell
.venv\Scripts\python -m pytest -q tests/test_units.py::test_schema_contract
```

Trên macOS/Linux đổi `.venv\Scripts\` thành `.venv/bin/`. Nhấn đúp `ExamGuard.bat` (Windows) hoặc `ExamGuard.command`
(macOS) để tự cài môi trường, build frontend khi mã đổi, chạy server ở `http://localhost:8100` và mở trình duyệt. Hai file
làm cùng các bước, sửa một file thì sửa cả file kia. `ExamGuard.bat` phải giữ CRLF và UTF-8 **không BOM** (`chcp 65001` ở dòng
2; BOM làm hỏng dòng `@echo off`, LF làm `goto` nhảy sai nhãn, `.gitattributes` ghim `*.bat eol=crlf`); nó kiểm tra
`/api/health` qua `127.0.0.1` vì trên Windows `localhost` thử `::1` trước và mất ~2 giây mới lùi về IPv4.

Frontend (Node 20+, chạy trong `frontend/`):

```powershell
npm install        # postinstall chép WASM MediaPipe/Silero + tải BlazeFace vào public/
```
```powershell
npm run build      # tsc --noEmit rồi vite build -> frontend/dist (backend tự serve nếu có)
```
```powershell
npm test           # node --test tests/*.test.ts
```
```powershell
npm run typecheck
```

Khi sửa giao diện: `npm run dev` (http://localhost:5173) song song với uvicorn. Camera chỉ hoạt động trên `localhost`
hoặc `https://`.

Notebook: sửa `notebooks/src/*.py` hoặc `notebooks/eg_common.py`, **không sửa `.ipynb` trực tiếp** (sẽ bị ghi đè), rồi:

```powershell
python notebooks/build_notebooks.py
```

Triển khai / tải:

```powershell
docker compose up -d --build
```
```powershell
python loadtest/simulate_candidates.py -n 1000 --minutes 5
```

## Ba "hợp đồng" xuyên suốt hệ thống

Đây là phần dễ làm sai nhất: cùng một công thức được cài ba lần ở ba nơi và phải khớp nhau.

1. **`shared/feature_schema.json`** — danh sách 54 đặc trưng / cửa sổ 2 giây, kèm `modality`, `scale`, `source`
   (`client` = trình duyệt tính, `server` = pipeline bổ sung). Thứ tự phần tử trong mảng `features` **là** thứ tự
   chiều của vector mô hình; đổi thứ tự là làm hỏng mọi mô hình ONNX đã xuất (`FusionScorer` kiểm tra metadata
   `features` và từ chối nạp). Backend expose nguyên file qua `GET /api/schema`; `build_notebooks.py` nhúng nó vào
   mỗi notebook bằng `%%writefile`.
2. **Công thức đặc trưng**: `frontend/src/monitor/features.ts` (bản chạy thật, hàm thuần, có test ở
   `frontend/tests/features.test.ts`) ↔ `notebooks/eg_common.py` (bản Python cho notebook 01/03/04). Sửa một bên
   phải sửa bên kia — `headPose`/`head_pose`, `faceWindow`/`face_window`, `keystrokeWindow`/`keystroke_window`,
   `privatize`, `audioWindow`, `timeVsExpected`, `mergeFaces`/`merge_faces`. Tương tự `pipeline.py::confirm_objects` ↔
   `eg_common.py::confirm_objects`.
3. **Baseline luật ngưỡng**: `backend/app/services/risk.py::RULES` ↔ `eg_common.py::rule_score` (+ `calibrate_model`,
   `hybrid_score`). Notebook 03 so sánh mô hình với chính bộ luật này, nên hai bản phải cùng trọng số.

`eg_common.py::nms`/`yolo_summarize`/`letterbox` cũng là bản sao của `backend/app/services/vision.py`.

## Kiến trúc

### Luồng dữ liệu trong giờ thi

```
frontend/src/monitor/*  ──1 WebSocket──▶  routers/exam.py (ws_router)  ──▶  Pipeline.ingest_*
   face.ts (BlazeFace 1fps)                                                      │
   audio.ts (Silero VAD)                                                         ├─ bus.publish_features
   browser.ts (tab/focus/paste/IME)                                              └─ bus.publish_frame(high|low)
   screenshot.ts (320px, rõ mặt)                                                          │
   features.ts ──▶ cửa sổ 2 giây                            services/bus.py (InMemory | Redis Streams)
   store.ts (đệm IndexedDB khi mất mạng)                              │                  │
   transport.ts ──▶ gửi + gửi bù                      _feature_loop            _frame_loop
   warnings.ts ◀── cảnh báo từ server                        │                      │
                                                   risk.py (chấm)        vision.py (YOLO theo lô)
                                                             │                      │
                                                   ghi lô CSDL + cờ   ──▶ cập nhật xác suất vật thể
                                                             │              (khung bị bỏ sau khi xử lý)
                                                   Hub.publish ──▶ /proctor dashboard (WebSocket)
```

`backend/app/services/pipeline.py` là trái tim hệ thống: `AttemptState` giữ trạng thái mỗi phiên trong RAM
(risk, trạng thái ẩn GRU `h`, xác suất vật thể có TTL 15 giây, chùm khung bằng chứng, cooldown cảnh báo). Hai worker
`asyncio` độc lập đọc hai hàng đợi; ghi CSDL luôn theo lô qua `asyncio.to_thread`.

Những bất biến đã mã hóa trong pipeline, đừng vô tình phá:
- Cửa sổ gửi bù sau khi mất mạng (`t_index <= last_t_index`) **được lưu nhưng không làm đổi** risk hiện tại.
- Khung hình chỉ được ghi xuống đĩa khi có cờ (`_save_evidence`, `EVIDENCE_FRAMES=flagged`); ngoài ra bị bỏ. Mỗi ảnh
  có file `.json` cùng tên (lý do chụp, hộp mặt máy thí sinh gửi, hộp YOLO từ `YoloDetector.detect`) để
  `EvidencePlayer.tsx` phát lại chuỗi khung có vẽ hộp. Ghi file `.json` hỏng không được làm hỏng lô ghi CSDL.
- **Chùm khung ±10 giây** (`monitor.ts::burst`): máy thí sinh luôn giữ một vòng đệm 10 giây khung **trong RAM, không gửi
  đi**; có sự kiện mới gửi phần trước đó + 3 khung dày 400 ms + 10 giây sau, cùng một `cid`. Hệ quả trong
  `_save_evidence`: **không** được xoá sạch `st.burst` sau mỗi lần ghi (phần sau còn đang tới) và **không** được cắt theo
  thời điểm nhận (phần trước có `t_rel` sớm hơn tới 10 giây). `Pipeline.forget` ghi nốt phần còn trong đệm khi nộp bài.
  Chùm khung (tính năng `objects`, YOLO chạy trên đó) và clip (tính năng `clips`) độc lập: tắt một cái thì cái kia vẫn chạy.
- File bằng chứng nằm ở `evidence/exam_<id>/attempt_<id>/`; bản cũ nằm phẳng ở `evidence/attempt_<id>/` nên luôn đi qua
  `clips.evidence_file`, đừng tự ghép đường dẫn. Dọn bằng chứng phải xóa cả file `.json` đi kèm ảnh và clip.
- **Clip bằng chứng (video + âm thanh)** — `frontend/src/monitor/clips.ts` ↔ `backend/app/services/clips.py`: máy thí
  sinh ghi liên tục vào bộ đệm vòng ~15 giây **trong RAM, không gửi**; sự kiện (`monitor.ts::evidence`: quay đầu đi,
  không thấy mặt, rời cửa sổ rồi quay lại, nhiều mặt, tiếng nói; hoặc server gửi `{"type":"clip"}` khi YOLO thấy vật
  thể / có cờ mới) → gửi các đoạn WebM ~4 giây phủ 10 s trước + 10 s sau, tối đa 40 s/clip, nghỉ 15 s giữa hai clip
  (`ClipPlanner`, có test). Mỗi đoạn là một MediaRecorder riêng vì mảnh `timeslice` sau mảnh đầu không phát riêng
  được. Server giữ đoạn tạm ở `clips_tmp/` (mất khi khởi động lại), chỉ chuyển vào bằng chứng khi có cờ gần đó
  (`Pipeline._take_pending` / `_attach_now`), quá 180 s thì xóa. Bắt buộc `Attempt.consent_at` (ô đồng ý ở Precheck)
  — `/api/exam/start` trả 409 nếu kỳ thi bật `clips` mà chưa đồng ý; test gửi `CONSENT`.
- Dashboard chỉ nhận đẩy khi risk đổi ≥ 2 điểm hoặc sau 10 giây — đừng đổi thành đẩy mọi cửa sổ.
- Vật thể phải có ở **≥ 2 khung gần nhau** mới tính (`confirm_objects`, điểm cao thứ hai). Khung mẫu gửi ~2 giây một
  lần (`SAMPLE_FRAME_SECONDS`), nên quay lại "khung mới nhất ghi đè" sẽ vừa mất phát hiện vừa tăng cờ sai. Tải YOLO =
  số thí sinh / `SAMPLE_FRAME_SECONDS` khung/giây.
- `FaceTracker.detect` gộp hai hộp của cùng một đầu (BlazeFace hay trả vậy); hộp bị gộp vẫn nằm trong `dup`.
- Hàng đợi khung có 2 mức ưu tiên: chùm sự kiện (`high`) luôn giữ, khung mẫu (`low`) bị bỏ khi quá tải.

### Trang thử camera (`/test/camera`)

`pages/test/CameraTest.tsx` + `routers/devtest.py`: bật camera, xem xác suất từng lớp, fps và tỉ lệ phát hiện của từng tình
huống mà không tạo phiên thi. Dùng lại đúng `FaceTracker`, `cameraFrame`, `keystrokeWindow`, `YoloDetector` và `RuleScorer`
của giờ thi — đừng cài lại công thức riêng ở đây, số đo sẽ lệch hệ thống thật. Không ghi CSDL, không lưu ảnh; cả nhóm
`/api/dev/*` trả 404 khi `DEV_QUICK_LOGIN=0`. Chỉ chấm bằng luật mặt/vật thể/nhịp gõ, không chạy GRU và không có luật trình duyệt.

### Chấm rủi ro (`services/risk.py`)

Hai bộ chấm cùng interface. `RuleScorer` là baseline luật ngưỡng, điểm = `1 - Π(1 - weight)` của các luật trúng, kèm
lý do đọc được cho giám thị; luật bị bỏ qua nếu `masks[modality]` = 0 (phương thức đó không có dữ liệu).
`FusionScorer` nạp GRU streaming từ ONNX và trả **`max(điểm luật, điểm mô hình đã hiệu chỉnh)`** — luật là mức sàn,
có mô hình cũng không bao giờ thấp hơn.

`FusionScorer.__init__` từ chối mô hình nếu thiếu `deploy_ok=1`, `model_cut ∈ (0,1)`, hoặc metadata `features` khác
`feature_schema.json`. Đây là cổng chặn có chủ ý: chỉ mô hình đã chứng minh hơn luật trên OEP (notebook 03) mới được
chạy thật. Nạp thất bại → tự quay về `RuleScorer` (xem `load_scorer`), server vẫn chạy.

**Hai cửa sau đang BẬT MẶC ĐỊNH trong nhánh phát triển này**, để chạy `uvicorn` trần là thử được ngay:
`DEV_QUICK_LOGIN` mở `/api/auth/dev-login` + `/api/auth/dev-staff-login` (vào thẳng phiên thi, dashboard giám thị,
trang quản trị — **không cần mã dự thi hay mật khẩu**) và hiện lối tắt ở trang chủ; `FUSION_ALLOW_UNVALIDATED` cho
nạp `fusion_gru.onnx` thiếu `deploy_ok=1`, lúc đó `model_cut` lấy từ `FUSION_MODEL_CUT` (mặc định 0,5) chứ không
phải từ notebook 03, nên **điểm rủi ro không có thang chuẩn**. Server cảnh báo cả hai ở dòng khởi động và ghi
`AuditLog` mỗi lần dùng. **Trước khi chạy thi thật: `DEV_QUICK_LOGIN=0 FUSION_ALLOW_UNVALIDATED=0`.** Kiểm tra chiều
và thứ tự đặc trưng thì không nới được — đó là tính đúng đắn, không phải chính sách.

Điểm phiên: `risk_t = max(0.9 * risk_{t-1}, 100 * window_score)`. Gắn cờ khi `risk >= tier_thresholds[device_tier]`
(`TIER_THRESHOLDS=low:70,mid:60,high:60`) — ngưỡng theo hạng máy để công bằng giữa thiết bị yếu/mạnh. Cờ đóng lại khi
risk < 0,7 × ngưỡng.

### Mô hình (đưa vào `backend/models/`)

Không có mô hình nào trong repo (`backend/models/.gitkeep`). Hệ thống chạy đủ chức năng mà không có mô hình: thiếu
YOLO → bỏ phân tích vật thể; thiếu/không hợp lệ fusion → dùng luật. Mô hình sinh ra từ `notebooks/`:
`02_yolo_proctor` → `proctor_yolo.onnx`, `03_fusion_mil` → `fusion_gru.onnx`. Cả hai notebook này chạy được trên
Kaggle lẫn Colab; trên Kaggle thì OEP mount sẵn (notebook 03 bỏ hẳn bước tải 12 GB và khóa API), file ra nằm ở
`/kaggle/working` nên **phải Save Version**, và `proctor_yolo.onnx` / `keystroke_windows.parquet` /
`oep_features_v2_<mã>.npz` được tìm cả trong `/kaggle/input` qua `find_input` — tải lên thành dataset là dùng được
ngay, không chép tay. Đặc trưng OEP đã trích đáng tải lên lại: trích lại mất 30–60 phút.

Notebook 02 trộn bốn nguồn (COCO, Open Images, FPI-Det, webcam tự quay) mà **mỗi nguồn chỉ ghi nhãn một phần lớp**. YOLO
coi vật không có nhãn là nền, nên thêm nguồn mới thì phải qua mục 2d (`fill_split`: YOLO11m bù người/sách/laptop/tv);
bỏ bước đó là làm hỏng lớp `person`, tức luật "người thứ hai". `PIXELATE_FACES` phải khớp trình duyệt đang chạy. Quyết
định thay mô hình dựa vào mục 6b (webcam của **người chưa từng thấy**, chia theo người), không dựa vào AP ở mục 5. Notebook so
nhiều mô hình (`CANDIDATES`: YOLO11n, YOLO26n/s) và tự chọn; mỗi mô hình lưu ở `yolo_candidates/<mã dữ liệu>/` để chạy tiếp
được. Đầu ra YOLO có hai dạng (thô `[4+nc, N]`, hoặc `[N, 6]` không cần NMS của YOLO26): `vision.py::yolo_raw` ↔
`eg_common.py::yolo_raw` quy về một dạng. Bề ngang khung máy thí sinh gửi đi theo cỡ ảnh của mô hình
(`YoloDetector.frame_width`, 320–480, qua `/api/exam/state`); đổi cỡ thì tải YOLO tăng theo (480 px ≈ 2,3 lần 320 px).

Notebook 09 đo **khoảng cách miền** của YOLO: notebook 02 huấn luyện trên COCO/Open Images (bản cũ *mô phỏng* mờ mặt),
còn 09 chạy nó trên khung OEP thật đã qua đúng `browser_frame`. Nhãn ở **mức khung** (lớp nào có trong khung +
đếm người) chứ không phải hộp — đó là lựa chọn đúng chứ không phải cắt bớt, vì `risk.py` chỉ tiêu thụ `obj_*` dưới
dạng một xác suất cho cả khung, và chỉ `obj_person_extra` cần hộp (mà cũng chỉ để đếm ≥ 2 người sau NMS). OEP
**không có** nhãn vật thể — nhãn sinh ra ở notebook này là nhãn của nhóm, phải nói rõ vậy khi viết bài. Notebook
này chạy được trên Kaggle (OEP mount sẵn ở `/kaggle/input`, không phải tải 12 GB) và trên Colab. Bộ OEP trên
Kaggle là **bản đăng lại của người thứ ba, License: Unknown**; bản chính thức ở `cvlab.cse.msu.edu/oep-dataset.html`.
Phần tinh chỉnh cần `proctor_yolo.pt` (notebook 02 nay tự chép ra cạnh file ONNX) — tinh chỉnh từ `yolo11n.pt` là
mô hình khác nên so sánh AP sẽ vô nghĩa, và notebook 09 từ chối làm thế.

Notebook 08 là bản chạy **không cần trông** của cả nhánh nhịp gõ (cùng thí nghiệm với notebook 01): hàng đợi 72 job,
mỗi job một file JSON trong `keystroke_overnight/jobs-<dấu vân tay dữ liệu>/`. Tên thư mục **không** mang dấu thời gian —
đó chính là điều kiện để "chạy lại = tiếp tục" (ngược với `fusion_v2/<thời điểm>/` của notebook 03, nơi mỗi lần chạy phải
độc lập) — nhưng **có** mang `DATA_SIG` băm từ (số mẫu, danh sách người, số nhãn), nên tải thêm dữ liệu là toàn bộ job
thành job mới thay vì lặng lẽ giữ kết quả cũ. Hàng đợi xếp **seed ở vòng ngoài** để mất kết nối giữa đêm vẫn còn bảng đủ
mọi cấu hình. Hàm đọc hai bộ dữ liệu nhịp gõ nằm trong `eg_common.py` (`download_keystroke_datasets`,
`load_vietnamese_keystrokes`, `load_english_keystrokes`, `keystroke_window_rows`) để notebook 01 và 08 dùng chung một bản.

**Hai cái bẫy dữ liệu đã thực sự làm hỏng một đêm chạy (02/12/2026, 63/63 job xong, 0 lỗi, số liệu vẫn không dùng
được):** `gdown` trước 6.1 chỉ lấy **50 file đầu** của một thư mục Drive rồi thoát với mã 0, nên bộ tiếng Việt chỉ về
`User1`…`User21` thay vì 45 người (Colab cài sẵn gdown cũ và `pip install gdown` **không** nâng cấp — phải
`--upgrade`); và các `.zip` của bộ tiếng Anh còn là con trỏ Git LFS thì phần Buffalo mất hẳn, còn lại 97% là SBU.
`VI_USERS_EXPECTED` + `REQUIRE_FULL_VI` ở notebook 08 nay chặn cả hai. Lưu ý khi đọc kết quả: nhãn `T` của bộ tiếng Anh
là **chép một đoạn văn cho sẵn**, không phải trả lời có LLM — AUC cao ở `setting=en`/`all` phần lớn là "phát hiện người
đang chép chính tả", nên bảng chính của bài báo là `setting=vi`.

### Nghiên cứu phát hiện kính AI (notebook 05–07 + `tools/`)

Hướng công việc ưu tiên hiện tại. Khác mọi phần khác của repo ở một điểm quan trọng: **đây là nghiên cứu giai đoạn 0,
chưa nối vào hệ thống chạy thật.** Notebook 05–07 không sinh mô hình nào cho `backend/models/`, không thêm đặc trưng
nào vào `shared/feature_schema.json`, và không có luật nào trong `risk.py`. Đừng "hoàn thiện" bằng cách nối chúng vào
pipeline — việc đó là giai đoạn 2, và điều kiện tiên quyết là có số liệu báo nhầm trên ≥ 100 phiên sạch thật.

- `tools/glasses_capture/index.html` — trang chạy **cục bộ** (Chrome/Edge, cần File System Access API), thu dữ liệu
  bằng webcam. Chế độ A quay video 20 s khi thí sinh quay đầu theo hiệu lệnh; chế độ B bắt **cặp khung tắt/bật đồng
  bộ từng mẫu sáng** (chờ 2 × `requestAnimationFrame` + 180 ms lắng) để ảnh vi sai chỉ còn phần do màn hình gây ra.
  Không gửi gì ra mạng. Đầu ra chép vào `MyDrive/examguard/glasses_raw/`.
- `05_glasses_optflow` — tái lập pipeline HotMobile '26. **Pipeline đó không có bước huấn luyện nào** (SAM 2.1 và
  RAFT dùng zero-shot, K-means không học tham số), nên không có gì để "huấn luyện lại" và không có ONNX để xuất.
  Sáu lựa chọn thiết kế bài báo bỏ trống được phơi thành tham số ở ô cấu hình; `CLIP_FRAC` là cái quan trọng nhất.
- `06_glasses_activeprobe` — đề xuất riêng: dùng màn hình thí sinh làm nguồn sáng biết trước. Đặc trưng chính là
  `hl_sat` (bão hoà màu của vùng sáng **có màu nhất**, không phải vùng sáng nhất — vệt gương vô sắc sẽ át tín hiệu).
  `REGION_REL` là sàn phát hiện, và đường cong độ nhạy ở mục 7b có vách đúng tại đó.
- `07_glasses_glint` — đề xuất riêng: vệt sáng gắn đầu. Dùng lại clip của notebook 05, không cần thu thêm. Gọi
  `eg_common.head_pose` (adapter 5 điểm YuNet → 4 điểm BlazeFace, miệng = trung điểm hai khoé) **đúng công thức
  production** để giai đoạn 2 đưa được sang `frontend/src/monitor/` mà không phải cài lại.

Bối cảnh, phản biện bài báo mẫu, so sánh các phương pháp khác và lộ trình: `docs/NGHIEN_CUU_PHAT_HIEN_KINH_AI.md`.
Đọc file đó trước khi đề xuất gì về hướng này. **Mục 8** của nó là danh sách GAP (G1–G20) — những chỗ hiện *chưa
biết*, kèm thứ tự việc cho buổi thử phần cứng; có số liệu mới thì cập nhật đúng dòng GAP đó, đừng viết lại mục.

### Những phần còn lại

- `services/paper.py`: sinh đề riêng cho từng thí sinh (hoán vị câu/đáp án, tham số, cách diễn đạt) + watermark hiển
  thị + truy vết lộ đề (`find_watermarks`, dấu vân tay nội dung). `safe_eval`/`sample_params` là sandbox tính toán
  tham số — có test chặn thực thi mã.
- `services/ai_features.py`: danh mục tính năng AI bật/tắt **theo kỳ thi** (`Exam.ai_features_json`, chỉ lưu khóa đã
  đặt, thiếu = bật). Áp dụng ở cả hai đầu: máy thí sinh (`monitor.ts`, đọc từ `/api/exam/state`) không chạy/không gửi,
  và pipeline che modality qua `FEATURE_MODALITY`, từ chối khung khi tắt `objects`, chỉ chấm luật khi tắt `fusion` —
  để máy thí sinh cũ vẫn bị chặn. Tắt `face` vẫn dò mặt nếu còn gửi ảnh (hộp mặt vẽ lên bằng chứng) hoặc còn xác thực lại.
  Repo không có hệ migration: cột thêm vào bảng đã có phải khai báo ở `db._LATE_COLUMNS`.
- `services/collusion.py`: phân tích sau giờ thi — chỉ số ω có điều kiện năng lực/độ khó, đáp án quy về đề gốc,
  ngưỡng Bonferroni, lọc trước bằng đáp án sai hiếm, DTW thời gian, nhóm Louvain (`networkx`).
- `services/bus.py`: `InMemoryBus` (1 tiến trình) và `RedisBus` (Redis Streams, nhiều tiến trình), cùng `Hub` /
  `CandidateHub` cho hai chiều WebSocket (dashboard giám thị / cảnh báo về máy thí sinh).
- `services/facereg.py`: FaceReg là **dịch vụ ngoài**, gọi server-to-server; `FACEREG_ADMIN_TOKEN` không bao giờ ra
  trình duyệt. Trống `FACEREG_URL` = chế độ thử, bỏ qua xác thực.
- `Exam.open_join` (tắt mặc định, quản trị bật trong tab Tổng quan): `POST /api/auth/join` cho bất kỳ ai biết mã kỳ thi
  vào bằng họ tên, tự tạo thí sinh `KHACH-xxxxx` + mã dự thi. Chỉ để thử luồng thí sinh — khác `DEV_QUICK_LOGIN` (cả
  server, chỉ vào thí sinh có sẵn). `tests/conftest.py` ghim `ADMIN_USERNAME` để `backend/.env` cục bộ không làm hỏng test.
- Phân quyền: chỉ có **thí sinh** và **cán bộ**. Mọi tài khoản cán bộ cùng quyền (`security.require_staff`, không còn
  `require_admin`); cột `User.role` admin/proctor chỉ còn để tương thích dữ liệu cũ — đừng dựa vào nó để chặn quyền.
- `routers/`: `auth` (JWT), `admin` (ngân hàng câu hỏi, kỳ thi, nhập CSV), `exam` (thí sinh + WebSocket
  giám sát), `proctor` (dashboard, chi tiết phiên, duyệt cờ = nhãn, thống kê C4/C5, xuất đặc trưng), `analysis`
  (thông đồng, truy vết lộ đề).
- Mọi lần giám thị xem bằng chứng đều ghi `AuditLog`; dữ liệu xuất ra chỉ có mã giả danh.
- Hồ sơ bằng chứng (`/proctor/evidence` → `/:examId` → `/:attemptId`): kỳ thi → thí sinh → hành vi bị ghi nhận.
  Tải `.zip` theo cờ / phiên / kỳ thi (`…/evidence.zip`, ảnh + clip, không ghi họ tên); dọn ở tab "Dọn bằng chứng" của
  trang quản trị. API tổng hợp ở `proctor.py` (`/evidence/exams…`); danh sách sự kiện tính là "bị ghi nhận" là `RECORDED_EVENTS`, có
  bản sao ở `frontend/src/components/eventLabels.ts` — sửa một bên phải sửa bên kia.
- Frontend: trang giám thị/quản trị bọc trong `components/Layout.tsx::StaffLayout` (thanh bên + tự kiểm tra đăng nhập,
  `adminOnly` chặn ở giao diện); trang công khai/thí sinh dùng `CenterLayout`. Thao tác có trạng thái chạy/lỗi dùng
  `useAction` trong `components/ui.tsx`; icon là SVG tự vẽ ở `components/Icon.tsx` (không thêm thư viện UI). Màu chỉ
  dùng biến CSS ở `styles.css` (có bản tối); nút đỏ/xanh dùng `--danger`/`--success`, không dùng `--bad`/`--ok`
  (hai biến này nhạt ở chế độ tối, chỉ dành cho chữ và nền nhãn).

## Nguyên tắc thiết kế không được vi phạm

- **Không truyền hình/tiếng liên tục, không gửi nội dung phím.** Rời máy chỉ có: 54 số/2 giây, JPEG 320px **rõ mặt**,
  ảnh crop khuôn mặt cho FaceReg (bỏ ngay sau khi tính điểm), và **clip video + âm thanh ~20 giây quanh sự kiện** khi kỳ
  thi bật `clips` và thí sinh đã đồng ý (thêm từ 12/2026 theo yêu cầu). Làm mờ mặt đã bỏ từ 12/2026 theo yêu cầu, để giám thị xác
  nhận hành vi: ảnh rõ mặt là dữ liệu cá nhân nhạy cảm, chỉ lưu khi có cờ, mọi lần xem đều ghi `AuditLog`, và lời
  thông báo cho thí sinh (CandidateLogin, Precheck) phải nói đúng điều đó. `eg_common.browser_frame` (mặc định
  `blur_faces=False`) phải xử lý ảnh khớp `face.ts::cameraFrame`.
- **Nhịp gõ được bảo vệ trước khi gửi**: chuẩn hóa theo 60 giây đầu + lượng tử hóa + nhiễu Laplace
  (`privatize`, `PRIVATE_KEYSTROKE_FEATURES`); đường cong privacy–utility ở notebook 04.
- **Hệ thống chỉ hỗ trợ — giám thị kết luận.** Không có thao tác nào tự khóa bài, kể cả khi risk tối đa. Mất mạng chỉ
  được ghi nhận, không coi là gian lận.
- **Cảnh báo tức thì cho thí sinh**: hành vi trình duyệt tự phát hiện được cảnh báo ngay trên máy
  (`monitor/warnings.ts`); chỉ các luật mà **server** mới biết (`SERVER_WARNINGS`: điện thoại, người thứ hai, tai
  nghe, sách, màn hình phụ) và trạng thái bị gắn cờ mới đẩy qua WebSocket.

## Lưu ý khi dùng kết quả notebook cho bài báo

- Số báo cáo của notebook 03 **chỉ lấy từ bảng OEP**. Phiên tổng hợp (`synth_session`) chỉ để bổ trợ huấn luyện: các
  đoạn gian lận tổng hợp được thiết kế quanh chính những tín hiệu mà luật ngưỡng dùng, nên kết quả trên dữ liệu đó
  **không** phải bằng chứng hiệu quả.
- OEP không có phiên sạch → không báo cáo báo nhầm (false positive) ở mức phiên; `TIER_THRESHOLDS` chỉ được đổi khi
  notebook 03 mục 8 tính được từ ≥ 100 phiên sạch **thật** mỗi hạng máy.
- Kiểm tra giấy phép từng bộ dữ liệu (hai repo keystroke không ghi license; OEP yêu cầu trích dẫn bài gốc).
