# Phát hiện thí sinh dùng kính AI — đánh giá bài báo mẫu & đề xuất hướng đi

Ghi chú nghiên cứu, 01/12/2026. Dùng cho hướng công việc ưu tiên hiện tại của ExamGuard.

---

## 1. Bài báo mẫu

**Hanting Ye, Tianyi Hu, Maria Gorlatova (Duke University). "No Guide, No Cheat: Detecting Smart Glasses via AR
Optical Signatures." HotMobile '26**, Atlanta, 25–26/02/2026, tr. 91–96. DOI `10.1145/3789514.3792055`,
giấy phép CC BY 4.0. Đây là **workshop paper 6 trang, tự nhận là "preliminary"** — không phải bài full.

Có một bài demo đi kèm cùng nhóm tác giả: *"Catch Smart Glasses If You Scan: Robot-Controlled vs. UI-Guided"*
(DOI `10.1145/3789514.3796255`, Best Demo Award HotMobile '26), chạy ứng dụng phát hiện trên Google Pixel 3 có UI
hướng dẫn quét. Nếu muốn theo hướng này nên đọc cả bài demo đó.

### 1.1 Ý tưởng

Kính AI đời mới dùng **waveguide** (ống dẫn sáng) nhúng trong tròng kính: light engine (MicroLED) nằm trong càng
kính, ánh sáng đi vào qua *couple-in grating*, phản xạ toàn phần dọc waveguide, rồi ra ở *couple-out grating* trước
mắt người đeo. Waveguide trong suốt nên nhìn trực diện không phân biệt được với kính thường. Nhưng cấu trúc cách tử
nhiễu xạ (diffractive grating) để lọt ra hai "dấu vết quang học":

| Dấu vết | Cơ chế | Khi nào xuất hiện |
|---|---|---|
| **Eye glow** | Một phần ánh sáng AR lọt ra phía ngoài qua couple-out grating | Chỉ khi màn hình AR **đang bật** |
| **Rainbow pattern** | Ánh sáng môi trường (đèn trần, nắng) bị cách tử tán sắc thành dải phổ | Cả khi màn hình **tắt** |

Cả hai **chỉ thấy được ở vài góc nhìn hẹp**, không thấy từ chính diện, và thoáng qua nên mắt thường không bắt được.
Số liệu bài báo (60 clip/mẫu kính): tỉ lệ khung hình có eye glow 13,87% (G1) / 15,55% (Air2) / 8,14% (Spectacles);
rainbow pattern 9,81% / 15,75% / 21,41%. Trường hợp thưa nhất: 12/692 khung (1,73%).

### 1.2 Pipeline (mục 4 của bài)

```
Điện thoại quét ~20 s quanh đầu người đeo (như enroll Face ID)
   → SAM 2.1 (small) tách mặt nạ vùng tròng kính trên từng khung
   → RAFT tính optical flow, chỉ trong vùng tròng kính (RoI)
   → K-means trên trường flow, chọn k bằng silhouette score
   → nếu có ≥ 2 cụm phân biệt ⇒ "fragmentation" ⇒ kết luận là kính AI
```

Lập luận cốt lõi: optical flow dựa trên **giả định hằng độ sáng** (brightness constancy,
`I(x,y,t) = I(x+Δx, y+Δy, t+Δt)`). Khi eye glow/rainbow xuất hiện rồi tắt trong vài khung, giả định này bị vi phạm
mạnh, sinh ra số hạng dư độ sáng, biểu hiện thành các mảng màu lạ (fragmentation) giữa vùng flow vốn đồng màu.
Chuyển sang miền optical flow cũng là **cơ chế bảo vệ riêng tư**: trường flow không còn chi tiết nhận dạng khuôn
mặt; bài báo nói optical flow + SAM chạy trong môi trường thực thi được bảo vệ của điện thoại, khung gốc bị xóa
ngay, chỉ gửi flow field + mặt nạ lên edge server.

### 1.3 Thực nghiệm và kết quả

- Thiết bị đích: **Even Realities G1, StarV Air2, Snap Spectacles**. Nhóm đối chứng: 3 kính thuốc thường (−8,50 D;
  −4,50 D; −4,50 D).
- Thiết bị phát hiện: iPhone 17 Pro, quay 720p, quét ~20 s/mẫu, 30 cặp clip/mẫu → **60 clip/mẫu kính**.
- Kính được **gắn lên đầu ma-nơ-canh và mặt nạ in 3D** — không có người thật.
- Xử lý trên PC: RTX 4090 / 64 GB RAM, PyTorch. SAM 2.1 small; RAFT huấn luyện trên FlyingChairs.
- Kết quả: detection rate trung bình > 80%. G1 đạt 83,3% (mặt in 3D) / 96,7% (ma-nơ-canh); Snap Spectacles chỉ
  ~60%. **False positive trên kính thường ~25%** ở cả hai mô hình đầu.

### 1.4 Nhận xét phản biện

1. **FP 25% là không dùng được trong phòng thi.** Nguyên nhân bài báo tự nêu: tròng kính thường bóng, phản xạ đèn
   trần cũng vi phạm hằng độ sáng. Với một kỳ thi 1.000 thí sinh mà 40% đeo kính, 25% FP nghĩa là ~100 người bị
   nghi oan. Đây là lỗi *fatal* cho triển khai, không phải nhược điểm nhỏ.
2. **Không có người thật.** Ma-nơ-canh/mặt nạ in 3D không có da (phản xạ thứ cấp), không có chuyển động vi mô,
   không có lông mi/mắt. Bài báo tự thừa nhận SAM tách mặt nạ kém trên mặt in 3D.
3. **n rất nhỏ**: 3 model kính AI, 3 kính thường. Không có khoảng tin cậy, không có kiểm định thống kê.
4. **Phụ thuộc thao tác quét của người**: bài báo nói quá trình quét làm thủ công nên biến thiên lớn, và dự định
   dùng tay robot (PincherX 100) + ROS để chuẩn hóa — nghĩa là số liệu hiện tại chưa kiểm soát được biến này.
5. **Chỉ xét bộ phận hiển thị.** Loa, camera, RF, nhiệt đều để ngỏ (bài báo liệt kê ở mục 6 như hướng tương lai).
6. "Detection rate" không nói rõ đơn vị: trên mỗi khung, mỗi clip, hay mỗi lần quét 20 s? Đây là chỗ mơ hồ ảnh
   hưởng trực tiếp đến việc tái lập.

---

## 2. Có tái lập / huấn luyện lại / chạy được không?

### 2.1 Kết luận ngắn

| Câu hỏi | Trả lời |
|---|---|
| Bài báo có công bố code? | **Không.** Không có link GitHub trong bài, trên trang lab Gorlatova, hay trang cá nhân Hanting Ye. Không có mục Artifact/Data Availability. |
| Có công bố dữ liệu (180 clip video)? | **Không.** |
| **Có "huấn luyện lại mô hình" được không?** | **Không có mô hình nào để huấn luyện lại.** Pipeline này **không có bước training**: SAM 2.1 và RAFT đều là mô hình pretrained dùng zero-shot, K-means là thuật toán không tham số học. Phần "học" duy nhất là chọn k bằng silhouette score, tính tại thời điểm chạy. Đây là điểm quan trọng nhất cần làm rõ: yêu cầu "huấn luyện lại mô hình của bài báo" **không áp dụng được** vì bài báo không huấn luyện gì cả. |
| Có **implement lại và chạy** được không? | **Có**, toàn bộ linh kiện đều mở và miễn phí. Nhưng chỉ chạy được trên **dữ liệu của mình**. |
| Có **tái lập được con số** 80% / 25% FP? | **Không**, với bất kỳ nỗ lực nào — thiếu dữ liệu, thiếu phần cứng kính, và thiếu 6 chi tiết thiết kế (mục 2.3). |

### 2.2 Linh kiện đều có sẵn

| Thành phần | Nguồn | Ghi chú |
|---|---|---|
| SAM 2.1 small | `facebook/sam2.1-hiera-small` (HuggingFace), Apache-2.0 | ~46 M tham số, chạy được trên T4 của Colab |
| RAFT | `torchvision.models.optical_flow.raft_small` / `raft_large` | Trọng số torchvision huấn luyện trên **Chairs + Things** (`C_T_V2`); bài báo nói **chỉ FlyingChairs**. Lệch nhẹ, cần nêu trong phần hạn chế nếu so sánh. Bản gốc `princeton-vl/RAFT` có checkpoint `raft-chairs.pth` đúng như bài báo. |
| K-means + silhouette | `sklearn.cluster.KMeans`, `sklearn.metrics.silhouette_score` | |

Đây là **pipeline inference-only**, chạy thoải mái trên Colab T4. Không cần RTX 4090 (4090 trong bài là để xử lý
180 clip nhanh, không phải yêu cầu tối thiểu).

### 2.3 Sáu chỗ bài báo không nói rõ, phải tự quyết

Đây là lý do chính không tái lập được số liệu, kể cả có dữ liệu:

1. **K-means cụm trên đặc trưng gì?** Vector flow `(u, v)` thô của từng pixel? Hay ảnh RGB của biểu diễn flow
   (hue = hướng, value = độ lớn)? Hay có thêm toạ độ `(x, y)`? Ba lựa chọn này cho kết quả khác nhau rõ rệt.
2. **k thử trong khoảng nào?** `k ∈ {1..5}`? `{2..8}`? Silhouette không định nghĩa được ở k=1, nên phải có luật
   riêng để quyết định "chỉ 1 cụm".
3. **"Cụm phân biệt" là gì?** Ngưỡng silhouette tối thiểu? Diện tích cụm tối thiểu (bao nhiêu pixel)? Không có
   ngưỡng thì nhiễu cũng tạo ra cụm thứ hai.
4. **Cặp khung nào?** Khung liên tiếp (t, t+1)? Có bỏ khung (stride)? Có làm mượt thời gian?
5. **Tổng hợp lên mức clip/lần quét ra sao?** Một khung có fragmentation là đủ kết luận, hay cần tỉ lệ khung vượt
   ngưỡng? Với rainbow pattern chỉ xuất hiện 1,73–21% khung, lựa chọn này quyết định toàn bộ trade-off
   detection/FP. **Đây là tham số quan trọng nhất và bài báo không công bố.**
6. **SAM được prompt thế nào?** SAM 2.1 cần prompt (điểm/box/text). Bài báo chỉ nói "mặt nạ kính được sinh ra".
   Khả năng cao dùng box từ một detector kính khác, hoặc điểm thủ công — chưa rõ.

### 2.4 Chặn cứng: phần cứng

Không có kính AI waveguide thật thì **không thể sinh dữ liệu positive**. Không có dữ liệu positive thì chỉ đo được
false positive, không đo được detection rate. Mô phỏng/render không thay thế được vì chính hiện tượng cần đo
(tán sắc bậc nhiễu xạ của một cách tử cụ thể) phụ thuộc thông số vật lý của từng model kính.

**Tiêu chí sống còn khi chọn: phải là waveguide NHIỄU XẠ.** Dấu vết rainbow của bài báo, và cả đặc trưng tán sắc
của đề xuất 5.1, chỉ sinh ra từ cách tử nhiễu xạ. Quang học birdbath (XREAL) hay module chiếu đơn mắt (Halliday)
**không sinh ra dấu vết nào** — mua về là không tái lập được gì.

Giá kiểm tra lại 02/12/2026, các nguồn lệch nhau, vẫn nên xác nhận trước khi mua:

| Thiết bị | Giá | Quang học | Camera | Ghi chú |
|---|---|---|---|---|
| **★ Rokid Glasses (RV101)** | **~16,99 triệu ₫** | **Waveguide nhiễu xạ** (micro-LED đơn sắc xanh JBD Hummingbird Mini II, 2 mắt, ~1.500 nit) | **12 MP** | **Mua được trong nước, chính hãng, BH 12 tháng.** Khớp threat model nhất: camera chụp đề + waveguide hiển thị đáp án. Có **bán gọng kính cận rời** → thu được ca "kính AI + tròng thuốc". Đơn sắc xanh ⇒ cách tử một bước (~520 nm), đúng giả định mô hình ở notebook 06 mục 7 hơn waveguide full-color 3 lớp. |
| Even Realities G2 | ~599 USD + ship + thuế | Waveguide nhiễu xạ | Không | Cùng họ model cho detection rate cao nhất trong bài báo. Không bán trong nước. Tròng thuốc +150 USD. |
| Meta Ray-Ban Display | ~799 USD / 749 GBP | Waveguide | Có | **Không mua được**: hàng cực hạn chế, mới chỉ US/UK/CA/EU. Đừng chờ. |
| Halliday | ~489–499 USD | **Module chiếu đơn mắt** | Không | Không sinh rainbow pattern. Không dùng để tái lập bài báo. |
| XREAL Air / One | ~299–599 USD | **Birdbath, không phải waveguide** | Không | **Bẫy mua hàng**: rẻ, phổ biến, nhưng không có cách tử ⇒ vô dụng cho hướng này. |
| Rokid AI Glasses Style, Ray-Ban Meta thường | ~8,99 triệu ₫ trở lên | **Không có hiển thị** | Có | Không có gì để phát hiện bằng quang học (vẫn là thiết bị gian lận qua camera + loa). |

**Khuyến nghị:** **1 Rokid Glasses RV101 mua trong nước** là đủ cho giai đoạn 1 — bài báo cần nhiều model để so
sánh *thiết bị*, còn ta cần chứng minh *phương pháp*, trên một thiết bị khớp threat model. Mua thêm gọng cận rời
cho ca khó nhất (G4).

**Trước khi tiêu ~17 triệu:** nhà bán lẻ uỷ quyền trong nước có máy demo. Mang laptop đã mở
`tools/glasses_capture/index.html` (chạy cục bộ, không gửi gì ra mạng) ra cửa hàng, xin quay **một** bộ chế độ B
với AR tắt → trả lời được câu đắt nhất (`hl_sat` có tách được không, G5/G7) trước khi quyết mua.

### 2.5 Việc làm được ngay, không cần kính

1. ~~Implement đủ pipeline (SAM 2.1 + RAFT + K-means/silhouette)~~ → **đã xong**: `notebooks/05_glasses_optflow`.
2. Đo **false positive** trên kính thường + mắt thường, bằng webcam và điện thoại, với nhiều điều kiện đèn
   (đèn trần LED, đèn huỳnh quang, cửa sổ, đèn bàn). Đây là đóng góp có giá trị ngay: con số FP 25% của bài báo
   gần như chắc chắn **còn tệ hơn** trên người thật trong điều kiện đèn tự nhiên, và chứng minh được điều đó là một
   kết quả đăng được.
3. Dựng **mô phỏng** phản xạ cách tử (phương trình cách tử `d(sinθ_m − sinθ_i) = mλ`) để kiểm tra độ nhạy của bộ
   phát hiện: tiêm fragmentation tổng hợp ở các cường độ khác nhau vào video kính thường, vẽ đường ROC theo cường
   độ tín hiệu. Cho biết tín hiệu phải mạnh bao nhiêu thì pipeline bắt được.
4. Mượn tạm: hỏi các lab XR/HCI trong ĐHQG hoặc cộng đồng để chụp dữ liệu một buổi.

**Lưu ý khi viết bài:** kết quả mô phỏng và kết quả tổng hợp **không** phải bằng chứng hiệu quả — đúng nguyên tắc
đã ghi trong `README.md` mục 4 về notebook 03 và dữ liệu tổng hợp. Giữ nhất quán.

---

## 3. Vấn đề lớn nhất: threat model của bài báo lệch với ExamGuard

Đây là điều cần quyết định trước khi viết dòng code nào.

| | Bài báo | ExamGuard |
|---|---|---|
| Ai cầm camera | Giám thị, điện thoại rời | **Thí sinh**, webcam gắn laptop |
| Góc nhìn | Bán cầu quanh đầu, 20 s quét chủ động | **Một góc gần chính diện, cố định** — đúng cái góc bài báo nói là *không* thấy dấu vết |
| Thời điểm | Một lần, trước khi vào phòng | Suốt 60–120 phút |
| Kẻ tấn công thích ứng được? | Phải tháo kính | **Có thể đeo kính sau khi precheck xong** |

Hệ quả thực tế:

- **Chỉ quét ở precheck là vô dụng.** Thí sinh precheck bằng kính thường rồi đổi sang kính AI. Phải quét **lặp
  lại, ngẫu nhiên** trong giờ thi. Điểm tích hợp có sẵn: ExamGuard đã gửi **ảnh crop khuôn mặt mỗi 1–3 phút ngẫu
  nhiên** cho FaceReg (`REVERIFY_MIN_SECONDS`/`REVERIFY_MAX_SECONDS`) — ghép kiểm tra vùng kính vào đúng nhịp đó
  là gần như miễn phí về băng thông và không thêm xâm phạm riêng tư.
- **Góc nhìn chính diện là góc tệ nhất.** Bài báo nói rõ eye glow *không* thấy từ chính diện. Muốn có đa góc phải
  **yêu cầu thí sinh quay đầu** (như enroll Face ID) — làm được ở precheck, và làm được 1–2 lần giữa giờ như một
  "spot check" có hướng dẫn trên màn hình. Cần cân nhắc: việc này gây gián đoạn làm bài, phải đo.
- **Ta có một lợi thế bài báo không có: ta điều khiển màn hình thí sinh.** Xem mục 5.1.

---

## 4. Các phương pháp khác đang có

### 4.1 Thực tế triển khai (Hàn Quốc, CSAT 11/2026) — bài học quan trọng nhất

Hàn Quốc vừa trải qua bê bối gian lận bằng kính AI và đã triển khai biện pháp thật cho kỳ thi CSAT 19/11/2026:

- **RF detector bị loại.** KICE kết luận máy dò tần số vô tuyến **không khả thi** cho CSAT vì rủi ro báo sai do
  điều kiện khác nhau giữa các điểm thi. Đây là dữ kiện mạnh: cơ quan thi quốc gia có ngân sách đã thử và bỏ.
- Dùng **máy dò kim loại làm sàng lọc đầu** — dù kính AI rất ít kim loại nên hiệu quả hạn chế.
- Dùng **người**: mỗi điểm thi có 1–2 "smart glasses inspector" được huấn luyện nhận dạng đặc điểm vật lý của
  thiết bị; riêng Seoul huấn luyện 239 giám thị.
- Dùng **luật thay vì công nghệ**: mang kính AI vào phòng thi, dù không dùng, bị huỷ kết quả buổi thi đó
  (cheating offense No. 9); từ chối cho kiểm tra cũng bị xử lý.
- Giới quan sát phê rằng biện pháp cuối cùng vẫn là mắt giám thị → **đây chính là khoảng trống mà một phương pháp
  tự động lấp vào**.

Rút ra cho ExamGuard: (a) không đầu tư vào RF; (b) **chính sách + cảnh báo trước** có tỉ lệ chi phí/hiệu quả cao
hơn bất kỳ mô hình nào, nên làm trước; (c) khoảng trống kỹ thuật thật nằm ở **phát hiện tự động không xâm phạm**.

### 4.2 Các hướng kỹ thuật trong/ngoài giới học thuật

| Hướng | Cơ chế | Đánh giá cho ExamGuard |
|---|---|---|
| **Quang học bị động** (bài báo mẫu) | Eye glow + rainbow, optical flow | Khả thi về nguyên lý, FP quá cao, cần đa góc |
| **RF / BLE / Wi-Fi** | Kính ghép BLE với điện thoại, stream qua Wi-Fi | **Trình duyệt không truy cập được** radio → bất khả thi trong kiến trúc ExamGuard. Và KICE đã loại. Chỉ dùng được nếu có phần cứng tại phòng thi. |
| **Kim loại** | Máy dò | Không áp dụng (thi từ xa), hiệu quả thấp |
| **Nhiệt** (HeatDeCam, CCS'22) | Phát xạ nhiệt của thiết bị | Cần camera nhiệt → không áp dụng |
| **ToF dò thấu kính** (LAPD, SenSys'21) | Sensor ToF của điện thoại dò ống kính ẩn; 88,9% vs 46% mắt thường | Chỉ dò **camera**, không dò waveguide. Cần sensor ToF, FoV hẹp ~20°, ToF chỉ 320×240. Không áp dụng từ xa, nhưng nếu kính có camera (Rokid, Ray-Ban Display) thì đây là tín hiệu bổ sung tại điểm thi. |
| **NIRF** (MobiCom'25, cùng tác giả Hanting Ye) | Phản xạ hồng ngoại dò camera sau màn hình; 89,5% vs 14,4% của máy thương mại | Cần nguồn NIR; webcam có lọc IR. Không áp dụng từ xa. |
| **Phân loại ngoại hình** | CNN/YOLO phân biệt kính AI vs kính thường theo hình dáng (càng kính dày, bản lề, mũi kính có điện tử) | Khả thi nhất về chi phí, nhưng **không có dataset công khai nào** (SoF có `glassesType` nhưng chỉ phân loại kính thuốc/kính mát; FFHQ-eyeglasses chỉ có bounding box). Các bộ trên Roboflow Universe gắn nhãn tuỳ tiện, không dùng được làm ground truth. Và sẽ hỏng khi ra model kính mới. |
| **Gaze** (vd. arXiv 2409.16923, AI-assisted gaze detection for proctoring) | Hướng nhìn lệch khỏi màn hình | ExamGuard **đã có** `head_away_ratio`. Chưa khai thác dạng mẫu "đọc" khi nhìn ra ngoài. Xem mục 5.3. |
| **Thay đổi môi trường thi** (vd. PEACE-TEST-PROTOCOL, arXiv) | Đề thi mã hoá phân cực, chỉ đọc được qua kính do hội đồng phát | Phòng thi tập trung thì hay; thi từ xa không áp được. Nhưng **ý tưởng "làm đề không đọc được bằng camera" thì áp được** — xem mục 5.4. |
| **VLM trên keyframe** | Bài báo mẫu tự đề xuất: dùng VLM suy luận fragmentation là eye glow / rainbow / phản xạ thường | Hợp lý; lọc keyframe rồi mới gửi VLM để giảm token. Là cách hạ FP nhanh nhất. |

Chưa tìm thấy công trình nào trả lời câu "phát hiện người đang đeo near-eye display từ hành vi nhìn" — các bài về
vergence/gaze trong HMD đều **giả định đã biết** người đó đeo HMD. Đó là một khoảng trống.

---

## 5. Đề xuất của tôi

Xếp theo **(giá trị khoa học × khả thi) / chi phí**. Hai đề xuất đầu là mới, chưa thấy trong tài liệu.

### 5.1 ★ Thăm dò quang học chủ động bằng chính màn hình thí sinh (đề xuất chính)

**Lợi thế riêng của ExamGuard: ta sở hữu nguồn sáng.** Màn hình laptop là một nguồn sáng lập trình được, đặt đúng
hướng, biết trước phổ, biết trước vị trí, biết trước thời điểm. Bài báo mẫu phải chịu đựng ánh đèn trần không biết
trước — đó chính là nguồn gốc 25% FP của họ.

Cách làm (ở precheck, và lặp lại ngẫu nhiên giữa giờ trong ~2 giây):

1. Trình duyệt hiển thị toàn màn hình một **chuỗi mẫu đã biết**: nháy trắng; quét lần lượt R, G, B thuần; một dải
   sáng hẹp di chuyển ngang rồi dọc.
2. Webcam ghi vùng tròng kính đồng bộ theo từng khung.
3. Phân tích **vi sai**: lấy ảnh khi mẫu bật trừ ảnh khi mẫu tắt → cô lập đúng phần phản xạ do màn hình gây ra,
   loại bỏ đèn trần và nền.

> **Cập nhật sau khi tính phương trình cách tử ra số thật** (`notebooks/06_glasses_activeprobe`, mục 7): bậc thoát
> được ra không khí là **m = −1**, và nó nằm ở góc **−8° … −78°**, không bao giờ gần chính diện. Hai hệ quả:
> (a) đây là **suy ra từ vật lý đúng y quan sát trung tâm của bài báo mẫu** ("chỉ thấy ở vài góc nhìn hẹp, không
> thấy từ chính diện") — một xác nhận độc lập, đáng viết vào bài; (b) **thứ tự ưu tiên đặc trưng dưới đây đã đổi**:
> tách R–B khi bậc thoát được là 15–37°, tức hàng trăm pixel, nên các bậc *không* nằm cùng một vùng tròng kính nhỏ.
> Vì vậy đếm bậc là đặc trưng **yếu**, còn **bão hoà màu** mới là đặc trưng mạnh nhất. Và vì bậc chỉ thoát ở góc
> tới ≥ 15–30°, **thăm dò ở đúng chính diện là chưa đủ** — phải kết hợp quay đầu, đúng như công cụ thu đang làm.

Ba đặc trưng phân biệt có cơ sở vật lý, xếp theo độ mạnh **sau khi đã sửa**:

- **★ Bão hoà màu dưới mẫu trắng.** Ở mỗi góc chỉ **một dải phổ hẹp** thoát ra khỏi cách tử, nên vệt nhiễu xạ
  **có màu rõ, bão hoà cao**. Phản chiếu gương của một màn hình trắng thì **vô sắc**. Thí nghiệm tổng hợp cho
  bão hoà 0,00 (gương) so với 0,82 (nhiễu xạ) — tách bạch gần như tuyệt đối. Lưu ý triển khai: phải đo bão hoà của
  vùng sáng **có màu nhất**, không phải vùng **sáng nhất**, nếu không vệt gương vô sắc (sáng hơn) sẽ át tín hiệu.

- **Tán sắc màu.** Tròng kính thường phản xạ **phản chiếu kiểu gương**: vệt sáng phản xạ giữ **đúng màu nguồn** —
  chiếu đỏ thuần thì vệt đỏ. Cách tử nhiễu xạ thì **tán sắc theo bước sóng**
  (`d(sinθ_m − sinθ_i) = mλ`): chiếu trắng thì vệt bị xoè thành dải phổ; và với mỗi màu thuần, góc lệch khác nhau
  → **vị trí vệt sáng dịch khi đổi màu nguồn, dù nguồn không đổi vị trí**. Kính thường tuyệt đối không có hiện
  tượng này. Đây là một **đặc trưng gần như nhị phân**, không phải "khác biệt thống kê".
- **Bậc nhiễu xạ (đã hạ xuống thành bổ trợ).** Một dải sáng hẹp đơn nhất có thể cho thấy bậc m = 0 và m = −1 cùng
  lúc trong khung; kính thường chỉ cho **một** ảnh phản chiếu. Nhưng theo tính toán ở trên, các bậc cách nhau hàng
  trăm pixel nên hiếm khi cùng nằm trong vùng tròng kính — giữ đặc trưng này vì rẻ, **không** coi là chính.

Vì sao đây là đóng góp mới và mạnh:
- Giải trực diện nhược điểm chí tử của bài báo mẫu (FP do phản xạ đèn): với nguồn **biết trước phổ và thời điểm**,
  phản chiếu gương và nhiễu xạ **tách được bằng vật lý**, không cần học máy đoán.
- Không cần quét đa góc bằng tay → hết biến thiên thao tác người dùng, chạy được ở góc chính diện.
- Hoạt động **cả khi màn hình AR tắt** (giống rainbow pattern, nhưng chủ động).
- Chạy được trên phần cứng thí sinh đã có: màn hình + webcam. Không mua gì thêm.
- Riêng tư: chỉ cần ảnh vi sai vùng tròng kính; nhất quán với nguyên tắc "dữ liệu thô không rời máy" của ExamGuard
  — có thể tính đặc trưng ngay trên máy và chỉ gửi vài con số.

Rủi ro đã biết, phải kiểm chứng: webcam rẻ có AWB/AEC tự động làm méo màu (phải khoá bằng
`MediaStreamTrack.applyConstraints`); độ phân giải webcam có đủ để thấy bậc nhiễu xạ ở khoảng cách 50–70 cm hay
không; tròng kính chống phản xạ (AR coating) của kính thường làm vệt phản chiếu yếu đi — tốt cho ta; người không
đeo kính thì phản xạ từ **giác mạc** cũng là phản chiếu gương, không tán sắc → vẫn phân biệt được.

**Thí nghiệm kiểm chứng tối thiểu (1 ngày, không cần kính AI):** chiếu các mẫu trên, quay kính thường + mắt
thường, xác nhận (a) vệt phản chiếu giữ nguyên màu nguồn, (b) chỉ có một vệt. Nếu đúng, ta đã có nửa negative của
dataset và chứng minh được đặc trưng là nhị phân. Chỉ cần 1 pha positive khi có kính.

### 5.2 ★ Vệt sáng "cố định theo đầu" (head-fixed glint)

Một quan sát hình học rất đơn giản mà chưa thấy ai dùng:

> Nguồn sáng trong phòng **cố định theo thế giới**. Màn hình AR **cố định theo đầu**.

Khi thí sinh quay đầu, phản xạ của đèn trần/cửa sổ **chạy ngang qua** tròng kính và giác mạc (vì góc tới đổi). Còn
eye glow của màn hình AR, cùng vệt sáng do light engine trong càng kính, **ở nguyên vị trí** tương đối với tròng
kính và với mắt — bất kể đầu quay hướng nào. Một vệt sáng *đứng yên trong hệ quy chiếu của đầu* là **bất thường
về mặt vật lý** nếu không có nguồn sáng gắn trên đầu.

Cách làm: theo dõi các điểm sáng trong vùng tròng kính/quanh mắt; dùng yaw/pitch **đã có sẵn** trong ExamGuard
(`headPose` trong `frontend/src/monitor/features.ts`) để chuyển vị trí vệt sáng sang hệ toạ độ gắn với đầu; tính
độ lệch của vệt sáng trong hệ đó khi đầu quay ≥ 20°. Vệt gắn thế giới → độ lệch lớn; vệt gắn đầu → độ lệch ~0.

Điểm mạnh: dùng chung đúng cơ chế quay đầu với 5.1 (và với phần quét đa góc của bài báo mẫu) nên không thêm thao
tác cho thí sinh; không cần nguồn sáng chủ động; dùng lại hạ tầng head pose đã có và đã test.
Điểm yếu: chỉ bắt được khi màn hình AR **đang bật**; cần ít nhất một lần quay đầu đủ rộng.

5.1 và 5.2 bổ sung nhau đẹp: 5.1 bắt cách tử (kể cả khi tắt), 5.2 bắt màn hình đang chạy. Kết hợp lại phủ cả hai
trạng thái với một thao tác "quay đầu + nháy màn hình" ~3 giây.

### 5.3 Nhịp nhìn kiểu "đang đọc" khi mắt không ở trên màn hình

Nội dung AR nằm ở **một vị trí cố định trong tầm nhìn** của người đeo (thường lệch lên/sang) và ở độ sâu ảo cố
định. Đọc nó sinh ra mẫu rất đặc thù, phân biệt với "ngó ra ngoài vì mất tập trung":

- saccade quét ngang đều đặn kiểu đọc dòng, rồi nhảy về đầu dòng (return sweep) — trong khi **đầu không hướng về
  màn hình**;
- hướng nhìn lệch đó **lặp lại cùng một hướng** qua nhiều lần, thay vì tản mạn;
- thời lượng mỗi lần ~1–4 giây (vừa đủ đọc một đáp án), không phải 0,3 giây kiểu ngó;
- giảm tần số nháy mắt trong lúc đó;
- **tương quan thời gian với lúc trả lời**: nhìn lệch cố định xong thì chọn đáp án ngay.

Đây là tín hiệu **đa phương thức, hợp với kiến trúc fusion đã có**, và quan trọng: **không phụ thuộc quang học**,
nên vẫn hoạt động nếu thí sinh dùng thiết bị không waveguide (tai nghe xương, đồng hồ, điện thoại ngoài khung
hình). Yếu nếu dùng một mình → đưa vào mô hình hợp nhất, không làm luật độc lập.

Chi phí thấp: thêm 4–6 đặc trưng vào `feature_schema.json` (modality `face`), tính trên máy trong
`frontend/src/monitor/face.ts`.

### 5.4 Làm đề thi khó đọc bằng camera (phòng ngừa, không phát hiện)

Threat model thật của thi từ xa không phải "kính hiển thị đáp án đã nạp trước", mà là:
**camera trên kính chụp màn hình → gửi lên AI đám mây → đáp án hiện trong tròng kính.** Nhắm vào mắt xích *chụp
màn hình* có khi hiệu quả hơn nhắm vào việc phát hiện kính.

Ý tưởng: **ghép xen thời gian (temporal interlacing)**. Màn hình 60–120 Hz, mắt người tích hợp theo thời gian. Chẻ
chữ của câu hỏi thành 2 nửa bù nhau, hiện luân phiên theo khung. Người xem thấy chữ liền; camera 30 fps (hoặc
camera có shutter không đồng bộ) chỉ bắt được một nửa nét chữ mỗi khung → ảnh gửi lên AI bị thiếu nét. Biến thể:
mã hoá phân cực (như PEACE-TEST-PROTOCOL cho thi tập trung), hoặc nhiễu màu đối nghịch mà mắt lọc được còn camera
thì không.

**Cảnh báo nghiêm túc, phải ghi vào bài:** đây là kỹ thuật dựa trên nhấp nháy → **nguy hiểm với người động kinh
quang kích (photosensitive epilepsy)** và gây mỏi mắt; vi phạm khả năng tiếp cận (accessibility). Không được bật
mặc định. Phải có đánh giá người dùng và đường thoát (chế độ không nhấp nháy, có giám thị trực tiếp). Tôi nêu ra
vì đây là hướng có giá trị khoa học, **không** khuyến nghị triển khai mà chưa qua hội đồng đạo đức.

### 5.5 Phân loại ngoại hình kính (bổ trợ, rẻ)

Thêm lớp `smart_glasses` vào `notebooks/02_yolo_proctor.ipynb` — hạ tầng đã có sẵn: YOLO11n 320 px trên khung đã
làm mờ mặt, đã có pipeline theo lô, đã có nhóm đặc trưng `obj_*`. Đặc trưng ngoại hình: càng kính dày bất thường
(chứa light engine + pin), bản lề to, mũi kính có điện tử, cạnh waveguide thấy được, đôi khi có camera ở góc.

Dữ liệu: không có bộ công khai dùng được. Phải tự dựng từ ảnh sản phẩm/review của ~20 model phổ biến + ảnh kính
thường từ FFHQ-eyeglasses (có bounding box) làm negative. **Rủi ro cao về tính tổng quát**: mô hình học được
"nhận ra 20 model này", không phải "nhận ra kính AI", và sẽ lạc hậu theo từng đợt sản phẩm mới. Dùng như tín hiệu
bổ trợ với trọng số thấp, **không** làm bằng chứng gắn cờ.

### 5.6 Chính sách + cảnh báo trước (làm ngay, chi phí gần bằng 0)

Hàn Quốc cho thấy đây là biện pháp có hiệu lực nhất trên thực tế. Với ExamGuard:
- quy chế: mang/đeo kính có hiển thị vào buổi thi = huỷ kết quả buổi đó, bất kể có dùng hay không;
- precheck hiện thông báo rõ điều đó, và yêu cầu thí sinh xác nhận (ExamGuard đã có cơ chế hộp thoại
  "Tôi đã hiểu" trong `frontend/src/monitor/warnings.ts`);
- trang giám thị có nút "yêu cầu thí sinh tháo kính và đưa lên camera", ghi vào dòng sự kiện (tái dùng ô
  "Gửi cảnh báo cho thí sinh" đã có).

Hiệu quả răn đe thật, và **tạo ra nhãn**: những phiên bị yêu cầu tháo kính và từ chối là dữ liệu quý.

---

## 6. Lộ trình đề xuất

> Danh sách những chỗ **chưa biết** (G1–G20) và thứ tự việc cho buổi thử phần cứng: **mục 8**.

**Giai đoạn 0 — công cụ và notebook ĐÃ DỰNG XONG, còn lại là thu dữ liệu**

| Thành phần | File | Trạng thái |
|---|---|---|
| Công cụ thu (webcam + mẫu sáng, chạy cục bộ) | `tools/glasses_capture/index.html` | xong |
| Tái lập pipeline bài báo + đo FP | `notebooks/src/05_glasses_optflow.py` | xong, chờ dữ liệu |
| Thăm dò chủ động + phương trình cách tử + độ nhạy | `notebooks/src/06_glasses_activeprobe.py` | xong, chờ dữ liệu |
| Vệt sáng gắn đầu | `notebooks/src/07_glasses_glint.py` | xong, chờ dữ liệu |

Sáu lựa chọn thiết kế ở mục 2.3 đã được phơi thành tham số ở ô cấu hình của notebook 05, và mục 6 của notebook quét
`SIL_MIN` × `CLIP_FRAC` thay vì chốt cứng một giá trị.

Việc còn lại của giai đoạn 0:
- Thu dữ liệu negative: 3–5 người, kính thường + mắt thường, 4 điều kiện đèn. Chế độ A **2 lần** và chế độ B
  **1 lần** cho mỗi tổ hợp. Đồng thuận bằng văn bản trước khi thu.
- Chạy notebook 05 → báo cáo **FP của phương pháp bài báo trên người thật**. Dự đoán: tệ hơn 25%.
- Chạy notebook 06 → xác nhận phản chiếu gương là vô sắc (`hl_sat` ≈ 0) và chỉ có một vệt; lấy ngưỡng ở phân vị 99%.
- Chạy notebook 07 → xác nhận **không** có vệt sáng negative nào gắn đầu (độ dốc ≈ 0).

**Giai đoạn 1 — tuần 2–3, cần 1–2 pha kính AI**
- Thu positive. Cùng người, cùng đèn, cùng webcam. Đây là dataset đầu tiên thuộc loại này có **người thật** —
  bản thân nó là đóng góp, và bài báo mẫu đã tự nêu "future evaluations should utilize facial models that more
  closely approximate realistic human anatomy".
- So sánh 4 phương pháp trên cùng một dataset: (a) bài báo mẫu (nb 05), (b) 5.1 chủ động (nb 06), (c) 5.2
  head-fixed glint (nb 07), (d) hợp nhất. Báo cáo ROC, không chỉ một cặp số. Cả ba notebook tự gán `label=1` từ
  `eyewear="smart"` trong meta của công cụ thu, nên chỉ cần thu thêm và chạy lại — không phải sửa code.
- Với notebook 06: thu riêng hai trạng thái màn hình AR **bật** và **tắt** (trường `ar_display`), vì `hl_sat` phải
  hoạt động ở cả hai, còn notebook 07 chỉ hoạt động khi bật.

**Giai đoạn 2 — tuần 4+, tích hợp**
- Thêm modality `eyewear` vào `shared/feature_schema.json` (nhớ: **thêm vào cuối** mảng `features`, đổi thứ tự là
  làm hỏng mọi mô hình ONNX đã xuất — xem `CLAUDE.md`).
- Tính đặc trưng trên máy trong `frontend/src/monitor/` + bản Python khớp trong `notebooks/eg_common.py`.
- Precheck: bước "quay đầu + nháy màn hình" ~3 giây trong `frontend/src/pages/candidate/Precheck.tsx`.
- Giữa giờ: ghép vào nhịp re-verify 1–3 phút đã có.
- `backend/app/services/risk.py`: thêm luật `SMART_GLASSES` — **trọng số thấp lúc đầu** cho đến khi có số FP trên
  ≥ 100 phiên sạch thật. Giữ đúng nguyên tắc luật là mức sàn, giám thị kết luận.

**Không làm:** RF (KICE đã loại, trình duyệt không truy cập được), nhiệt, ToF (không có sensor từ xa).

---

## 7. Rủi ro và đạo đức

- **Phân biệt đối xử với người đeo kính thuốc.** FP cao đánh trúng riêng nhóm này. Phải báo cáo FP **tách riêng
  theo việc có/không đeo kính, theo độ kính, theo lớp phủ**, giống cách ExamGuard đã tách thống kê theo hạng máy
  (C5). Không có số liệu này thì không được triển khai.
- **Không bao giờ tự động khoá bài hay kết luận.** Nguyên tắc đã có của ExamGuard, áp cho cả tín hiệu này.
- Thăm dò chủ động bằng màn hình nháy: xem cảnh báo ở 5.4; cả 5.1 cũng có nháy, dù ngắn (~2 s) — vẫn cần chế độ
  tắt và cảnh báo trước.
- Dữ liệu thu được là **ảnh mặt người thật** → cần đồng thuận có văn bản, lưu trữ có thời hạn, và chỉ công bố
  dataset ở dạng đã xử lý (vùng tròng kính, hoặc trường optical flow) nếu công bố.
- Nếu công bố: trích dẫn bài báo mẫu (CC BY 4.0 nên được phép dùng lại hình/nội dung có ghi nguồn), và nêu rõ
  phần nào là tái lập, phần nào là của mình.

---

## 8. GAP hiện tại — chốt ngày 02/12/2026

Danh sách những chỗ **chưa biết**, để buổi thử có kính AI + webcam 720p (dự kiến tuần 08–14/12/2026) nhắm đúng vào
chúng. Cột cuối nói buổi đó có trả lời được hay không: những GAP ghi "Không" cần việc khác, đừng kỳ vọng một buổi
thử giải quyết hết.

### 8.1 Dữ liệu

| # | GAP | Vì sao chặn | Buổi 720p trả lời? |
|---|---|---|---|
| **G1** | **Không có một mẫu positive nào.** Chưa có kính AI waveguide trong tay | Mọi ô `detect_rate` của notebook 05/06/07 để trống; ba notebook hiện chỉ chạy được nửa negative | **Có** (1 thiết bị, 1 người) |
| **G2** | **Không tồn tại bộ dữ liệu công khai nào** về người đeo kính AI gắn nhãn để phát hiện. Tìm lại 02/12/2026: bài báo mẫu không công bố 180 clip; SUPERGLASSES là ảnh **chụp bằng** kính (benchmark VQA, ngược hướng); bộ "Smartglasses" trên Roboflow Universe thực chất gắn nhãn biển báo/xe máy tiếng Indonesia; các survey chỉ liệt kê dataset **góc nhìn người đeo** (Aria Digital Twin, HoloAssist) | Không có baseline ngoài để so, không đánh giá chéo được. Mọi số đo sẽ là nội bộ, n nhỏ — **phải báo cáo đúng như vậy** | **Không** |
| **G3** | **Chưa thu negative có hệ thống**: 3–5 người, kính thường + mắt thường, 4 điều kiện đèn, chế độ A ×2 + chế độ B ×1 mỗi tổ hợp | Không có mẫu số thì không có con số FP nào, kể cả khi đã có positive | **Một phần** — buổi đó phải thu negative của **cùng người, cùng đèn, cùng webcam** |
| **G4** | **Chưa có FP tách riêng cho người đeo kính thuốc** (theo độ kính, theo lớp phủ) | Điều kiện **chặn triển khai** ở mục 7. Rokid có bán gọng kính cận rời nên thu được ca "kính AI + tròng thuốc" | **Một phần** |

### 8.2 Phần cứng camera — đây là cái buổi thử nhắm vào

| # | GAP | Vì sao chặn | Buổi 720p trả lời? |
|---|---|---|---|
| **G5** | **Sàn độ phân giải chưa biết.** Ước lượng: webcam 720p, FoV ngang ~65°, khoảng cách 60 cm → vùng tròng kính chỉ **~85 × 50 px**; bài báo quét bằng điện thoại ở gần nên có thể đang làm việc với diện tích pixel **gấp 20–50 lần** | Ba phương pháp chịu đựng khác nhau theo **bản chất tín hiệu**, và thứ tự này **chưa được đo**: nb05 cần *cấu trúc không gian* (phân mảnh optical flow) nên hỏng trước; 5.1 cần *màu* (thuộc tính từng pixel) nên bền hơn; 5.2 cần *vị trí một điểm sáng* nên bền nhất | **Có** — và 720p đúng là ca xấu nhất, nên buổi này có giá trị cao nhất ở đây |
| **G6** | **Chưa biết có khoá được AWB/AEC** trên webcam rẻ (`applyConstraints` với `whiteBalanceMode: "manual"`, `exposureMode`) | Nếu không khoá được, phép **vi sai** của 5.1 (khung tắt trừ khung bật, cách nhau 180 ms) bị cân bằng trắng tự động làm hỏng — hỏng cả phương pháp, không chỉ giảm độ chính xác | **Có**, đo trong một phút |
| **G7** | **Chưa biết `hl_sat` còn lại bao nhiêu** sau khi qua lấy mẫu chroma 4:2:0 của JPEG/webcam và bộ khử nhiễu của webcam rẻ | `hl_sat` là đặc trưng **mạnh nhất** của 5.1 (thử tổng hợp: 0,00 gương vs 0,82 nhiễu xạ). Nếu webcam nén mất bão hoà thì toàn bộ 5.1 phải thiết kế lại | **Có** |
| **G8** | **Công cụ thu chưa ghi thông số camera.** `tools/glasses_capture/index.html` hiện không lưu `track.getSettings()` / `getCapabilities()`, cũng không lưu số pixel đo được của vùng tròng kính | Dữ liệu thu về **không gắn được với độ phân giải thật** → mất phần lớn giá trị của buổi 720p, vì không vẽ được đường độ nhạy theo số pixel | **Việc phải làm TRƯỚC buổi thử** |

### 8.3 Phương pháp

| # | GAP | Vì sao chặn | Buổi 720p trả lời? |
|---|---|---|---|
| **G9** | **Sáu chỗ bài báo bỏ trống** (mục 2.3) đã phơi thành tham số ở notebook 05 nhưng **chưa chốt được giá trị nào**, nhất là `CLIP_FRAC` | Cần positive mới quét được ROC; không có giá trị thì không so sánh được với bài báo | **Có** (sơ bộ, n = 1 thiết bị) |
| **G10** | **`REGION_REL` là sàn phát hiện cứng của 5.1** và đường độ nhạy ở notebook 06 mục 7b có vách đúng tại đó — chưa biết vách đó nằm ở đâu theo **pixel thật** | Dưới sàn thì 5.1 không phát hiện được gì, bất kể ngưỡng đặt ra sao | **Có** |
| **G11** | **5.2 chỉ chạy khi màn hình AR bật** → phải thu **cả hai** trạng thái `ar_display`. Thêm nữa, Rokid dùng micro-LED **đơn sắc xanh**, nên eye glow chỉ có một màu — chưa biết điều đó làm 5.2 dễ hơn (màu rất đặc thù) hay khó hơn (chỉ một kênh màu mang tin) | 5.1 + 5.2 được thiết kế để phủ cả hai trạng thái AR; nếu 5.2 yếu thì trạng thái "AR đang bật" mất một nửa bằng chứng | **Có** |
| **G12** | **Mô hình cách tử một bước** ở notebook 06 mục 7 chỉ là ước lượng hình học bậc một, không phải mô phỏng quang học của waveguide thật | Mọi con số góc (m = −1 ở −8°…−78°) đều từ mô hình này. Rokid đơn sắc xanh làm giả định *mạnh hơn* (cách tử thiết kế cho ~520 nm, một bước) nhưng vẫn chưa kiểm chứng với cách tử thật | **Một phần** |
| **G13** | **Chưa có công trình nào** trả lời "phát hiện người đang đeo near-eye display **từ hành vi nhìn**" (đề xuất 5.3) — các bài về vergence/gaze trong HMD đều **giả định đã biết** người đó đeo HMD | Đây là khoảng trống học thuật, và cũng là phần ta chưa làm gì | **Không** |

### 8.4 Cò súng "đổi kính giữa giờ" (ý tưởng 02/12/2026, chưa viết thành mục 5.7)

Ý tưởng: thay vì quét lặp lại ngẫu nhiên giữa giờ (tốn, cắt ngang bài làm), chỉ quét lại **khi trạng thái kính
đổi**. Cò súng bền phải là "trạng thái kính trước và sau một quãng mặt vắng khỏi khung khác nhau", **không** phải
"thấy đúng động tác tháo kính" — nghiêng người ra ngoài khung 2 giây là thoát, mà khung chỉ lấy 1 fps.

| # | GAP |
|---|---|
| **G14** | Chưa có đặc trưng `eyewear_state` nào, và **chưa biết tỉ lệ nền**: thí sinh bình thường đổi kính bao nhiêu lần một phiên? (đo được trên đúng ≥ 100 phiên sạch mà `TIER_THRESHOLDS` đã đòi, không phát sinh buổi thu riêng) |
| **G15** | **Bằng chứng hiện không dùng được để phán kính**: khung gửi lên server bị pixel hóa cả khuôn mặt xuống **6×8 pixel** (`frontend/src/monitor/face.ts::blurredFrame`) → vùng mắt còn ~2×2 px. Quyết định chính sách **còn treo**: (a) chỉ gửi **số** (trạng thái trước/sau + mốc thời gian), hay (b) mở rộng hợp đồng riêng tư cho phép **crop vùng mắt không pixel hóa tại đúng khoảnh khắc đổi trạng thái**. Lựa chọn (b) đặt ảnh mặt rõ lên đĩa, trái nguyên tắc "dữ liệu thô không rời máy thí sinh" hiện hành → phải ghi vào tài liệu và nói trước với thí sinh |
| **G16** | **Đường vòng chưa bịt được**: đeo kính AI từ đầu, quét luôn với kính AI và màn hình AR **tắt** → không có "đổi trạng thái" nào để bắt. Cò súng **không thay được** quét quang học; lúc đó chính lần quét phải phân biệt kính AI với kính thường, tức là 5.1 (chạy cả khi AR tắt), còn 5.2 thất bại |
| **G17** | Không được cộng điểm rủi ro cho việc tháo kính (người viễn thị tháo kính đọc gần là bình thường; lau kính cũng vậy) — thiết kế đúng là **cò súng**, điểm rủi ro đến từ **kết quả lần quét lại**. Chưa viết thành luật/đặc trưng nào nên chưa có gì để kiểm chứng |

### 8.5 Tích hợp và đạo đức

| # | GAP |
|---|---|
| **G18** | **Chưa nối vào pipeline** (giai đoạn 2), và điều kiện tiên quyết vẫn là số FP trên ≥ 100 phiên sạch **thật** mỗi hạng máy |
| **G19** | **Chưa có mẫu đồng thuận bằng văn bản** và chưa có chính sách lưu trữ có thời hạn cho ảnh mặt thu được. **Cần trước khi thu người thật, kể cả buổi thử tuần tới** |
| **G20** | Chưa quyết **camera dưới sàn thì xử lý thế nào trong sản phẩm**. Hướng đúng đã có sẵn khuôn mẫu: đo năng lực camera ở precheck, dưới sàn thì **tắt phương thức** đó qua `masks[modality]` trong `risk.py` — không đoán, không hạ ngưỡng. Chưa cài, chưa đo |

### 8.6 Thứ tự việc cho buổi thử 720p

Làm **trước** buổi thử: G8 (ghi thông số camera vào công cụ thu) và G19 (mẫu đồng thuận). Thiếu G8 thì buổi thử mất
phần lớn giá trị.

Trong buổi, theo đúng thứ tự này — hết thời gian thì mất phần ít giá trị nhất:

1. **Chế độ B** (cặp khung tắt/bật mẫu sáng) với kính AI, **AR tắt** → `hl_sat`. Đây là câu hỏi đắt nhất: G5, G6, G7, G10.
2. **Chế độ B** với **cùng người**, kính thường và mắt thường, **cùng đèn, cùng webcam** → mẫu số cho G3.
3. **Chế độ A** (quay đầu 20 s) với AR **bật** → 5.2 (G11) và tái lập bài báo (G9).
4. Lặp bước 1–2 ở 2–3 điều kiện đèn khác.
5. Nếu có gọng kính cận: kính AI **kèm tròng thuốc** (G4).

Ghi lại cho mỗi lần thu: `track.getSettings()` (độ phân giải thật), có khoá được AWB/AEC không, khoảng cách
mặt–camera, model webcam, và trạng thái `ar_display`.

**Khác người, khác đèn, hoặc khác webcam giữa positive và negative là mô hình học sang thứ khác, không phải học kính.**

---

## 9. Nguồn

- [No Guide, No Cheat: Detecting Smart Glasses via AR Optical Signatures (HotMobile '26)](https://dl.acm.org/doi/pdf/10.1145/3789514.3792055) · [Scholars@Duke](https://scholars.duke.edu/publication/1817198)
- [Demo: Catch Smart Glasses If You Scan: Robot-Controlled vs. UI-Guided (HotMobile '26)](https://dl.acm.org/doi/10.1145/3789514.3796255)
- [Publications · Hanting Ye](https://hantingye.github.io/1_Publications) · [Gorlatova lab publications](https://gorlatova.pratt.duke.edu/publications)
- [Glasses off, sleeves up: CSAT security ramps up as answer to AI cheating scandal (Korea JoongAng Daily)](https://www.koreajoongangdaily.com/korea/glasses-off-sleeves-upnbspcsat-security-ramps-up-as-answer-to-ai-cheating-scandal/12977177)
- [Hidden in plain sight: Schools hunt for AI smart glasses ahead of college entrance exam](https://www.koreajoongangdaily.com/korea/hidden-in-plain-sight-schools-hunt-for-ai-smart-glasses-ahead-of-college-entrance-exam/12965932)
- [CSAT proctors undergo special training to spot AI smart glasses ahead of exam](https://www.koreajoongangdaily.com/korea/csat-proctors-undergo-special-training-to-spot-ai-smart-glasses-ahead-of-exam/12968090)
- [LAPD: Hidden Spy Camera Detection using Smartphone Time-of-Flight Sensors (SenSys '21)](https://sunbangjie.github.io/files/LAPD.pdf) · [KAIST CyPhy project page](https://www.cyphy.kaist.ac.kr/research/lapd)
- [AI-assisted Gaze Detection for Proctoring Online Exams (arXiv 2409.16923)](https://arxiv.org/pdf/2409.16923)
- [A Wearables-Driven Attack on Examination Proctoring (arXiv 2203.08217)](https://arxiv.org/pdf/2203.08217)
- [PEACE-TEST-PROTOCOL: Polarization-Keyed Examination Papers (arXiv)](https://arxiv.org/pdf/2611.31299)
- [SoF (Specs on Faces) dataset](https://sites.google.com/view/sof-dataset) · [Diverse Dataset for Eyeglasses Detection: Extending FFHQ](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11645010/)
- [Everyone Is Making Smart Glasses Now (UploadVR)](https://www.uploadvr.com/everyone-is-making-smart-glasses-now/) · [Even Realities G1 specs](https://lenscript.com/glasses/even-realities-g1) · [Halliday review (Engadget)](https://www.engadget.com/wearables/halliday-glasses-review-ambitious-smart-glasses-with-frustrating-flaws-130000207.html)
- [Combined Flicker-banding and Moire Removal for Screen-Captured Images (arXiv)](https://arxiv.org/pdf/2602.01559) — cơ chế banding do rolling shutter × PWM, dùng cho 5.4
- Tìm dataset (02/12/2026, **không có bộ nào dùng được** — xem G2): [SUPERGLASSES benchmark](https://arxiv.org/pdf/2602.22683) (ảnh chụp *bằng* kính) · [Smart Glasses for Ubiquitous Computing: A Layered Survey](https://arxiv.org/pdf/2611.23534) (bảng dataset góc nhìn người đeo) · [bộ "Smartglasses" trên Roboflow Universe](https://universe.roboflow.com/skripsiaplikasinew/smartglasses-pdfjp) (gắn nhãn biển báo Indonesia, không dùng được) · [Full-colour 3D holographic AR displays with metasurface waveguides (Nature 2024)](https://www.nature.com/articles/s41586-024-07386-0) (dữ liệu đo trên nguyên mẫu, xin qua email)
- Phần cứng (02/12/2026): [Rokid Glasses — VR&AR Wiki](https://vrarwiki.com/wiki/Rokid_Glasses) · [Rokid Glasses specs (arcompare)](https://www.arcompare.com/ar-glasses/rokid-glasses/) · bán trong nước: [CellphoneS](https://cellphones.com.vn/kinh-thong-minh-ai-ar-rokid-glasses-rv101.html), [Hoàng Hà Mobile](https://hoanghamobile.com/kinh-camera/kinh-thong-minh-rokid-glasses-rv101), [DroidShop (nhà bán lẻ uỷ quyền, có gọng cận rời)](https://www.droidshop.vn/san-pham/gong-kinh-can-kinh-rokid-glasess/) · [Even Realities G2 giá niêm yết](https://idevice.com/smart-glasses/even-realities/roadmap?view=price) · [Meta Ray-Ban Display 799 USD](https://engadget.com/wearables/meta-ray-ban-display-glasses-offer-an-ar-display-for-799-002921925.html) · [tồn kho cực hạn chế](https://pcgamer.com/hardware/due-to-extremely-limited-inventory-metas-smart-glasses-with-a-display-wont-be-shipping-outside-the-us-anytime-soon)
