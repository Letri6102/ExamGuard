# %% [markdown]
# # 08 · Chạy luân phiên xuyên đêm cho xong phần nhịp gõ (C1)
#
# Notebook 01 chạy **một lần mỗi thí nghiệm, một seed**, phải ngồi bấm từng ô. Notebook này làm **đúng cùng những
# thí nghiệm đó** nhưng dưới dạng một **hàng đợi job** chạy không cần người trông: treo máy buổi tối, sáng mở ra có
# bảng kết quả kèm độ lệch giữa các seed.
#
# **Ba tính chất cần cho một đêm:**
# 1. **Luân phiên, không tuần tự.** Hàng đợi xếp theo *seed ngoài, cấu hình trong*: xong seed 0 cho **mọi** cấu hình
#    rồi mới sang seed 1. Mất kết nối lúc 3 giờ sáng vẫn còn một bảng đầy đủ mọi cấu hình, chứ không phải vài cấu
#    hình xong hẳn và phần còn lại trắng.
# 2. **Chạy lại = tiếp tục, nhưng chỉ với cùng một bộ dữ liệu.** Mỗi job ghi một file JSON riêng vào
#    `keystroke_overnight/jobs-<dấu vân tay dữ liệu>/`. Thư mục **không** mang dấu thời gian (khác notebook 03)
#    nên chạy lại ô mục 5 là bỏ qua job đã xong, mất kết nối chỉ mất nhiều nhất **một** job. Nhưng tên thư mục
#    **có** mang dấu vân tay của dữ liệu vào (số người, số mẫu, nhãn): tải thêm dữ liệu là mọi job thành job
#    mới, vì kết quả cũ đo trên dữ liệu khác thì không còn so sánh được — đúng cái đã xảy ra đêm 02/12/2026.
# 3. **Một job lỗi không làm chết đêm.** Mỗi job có `try/except` + đồng hồ hẹn giờ riêng; lỗi được ghi vào JSON
#    kèm traceback rồi chạy tiếp job sau.
#
# **Lưới thí nghiệm** (3 mô hình × 8 cấu hình × 3 seed = 72 job):
#
# | Trục | Giá trị | Vì sao |
# |---|---|---|
# | Mô hình | `xgb` (đặc trưng tổng hợp), `tcn` (chuỗi), `gru` (chuỗi, nhân quả + max theo thời gian) | `gru` là **đúng dạng server chạy**: điểm từng cửa sổ rồi lấy max, không được xem tương lai |
# | Cấu hình | riêng `vi`, riêng `en`, `all`, chéo `vi->en`, `en->vi` | tổng quát hóa giữa hai ngôn ngữ |
# | Nhãn huấn luyện | `B,P,T` và `B,P,T,FP,FT` (chỉ tiếng Việt) | thí nghiệm chống né tránh |
# | `warmup_s` | 60 và 20 (cho `all` **và** `vi`) | **notebook 01 dùng 20 s, còn trình duyệt chuẩn hóa theo 60 s đầu.** Đo trên `all` thì 81% mẫu là SBU, nên phải có bản chỉ trên `vi` |
# | seed | 0, 1, 2 | khoảng dao động; notebook 01 chỉ có một seed |
#
# **Đầu ra** (`MyDrive/examguard/keystroke_overnight/`): `jobs/*.json` (một job một file, có cả điểm thô),
# `results_keystroke_overnight.csv`, và ô "TÓM TẮT" cuối notebook để sao chép vào bài báo.
# Nếu Drive chưa có `keystroke_windows.parquet` (notebook 01 tạo ra, notebook 03/04 cần) thì notebook này tạo luôn
# — bản `warmup_s=20`, trùng khớp với notebook 01. **Không ghi đè** nếu file đã có.
#
# **Không xuất mô hình.** Nhịp gõ vào hệ thống thật qua mô hình hợp nhất ở notebook 03, không phải một mô hình
# keystroke riêng; ở đây chỉ chọn cấu hình và lấy số liệu.
#
# Thời gian: ~4–6 giờ trên L4 cho cả 72 job (tải dữ liệu lần đầu ~10 phút). `BUDGET_HOURS` dừng sạch trước giờ hẹn.

# %%
!pip -q install --upgrade gdown      # BẮT BUỘC --upgrade: Colab cài sẵn gdown cũ, bản < 6.1 lặng lẽ chỉ tải 50 file đầu
!pip -q install xgboost pyarrow
!apt-get -qq install -y git-lfs > /dev/null && git lfs install --skip-repo > /dev/null

# %% [markdown]
# ## 1. Cấu hình và kết nối Drive
# **Ô này cần bạn có mặt**: nó mở cửa sổ xin quyền Google Drive. Mọi thư mục trên Drive được tạo tự động
# (`examguard/`, `examguard/keystroke_overnight/jobs/`), không phải tạo tay.
#
# Không mount được Drive thì ô này **dừng hẳn**: kết quả sẽ rơi vào `/content`, mà `/content` bị xóa sạch khi
# runtime chết — đúng cái đêm nay phải sống sót. Muốn chạy thử nhanh không cần Drive thì đặt `REQUIRE_DRIVE = False`.
#
# Sửa `BUDGET_HOURS` cho khớp số giờ bạn định treo máy; các biến còn lại hiếm khi phải đổi.

# %%
import collections
import hashlib
import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold

from eg_common import (FEATURES, MOD_OF, MOD_SLICES, SCALES, VI_USERS_EXPECTED, bootstrap_ap_diff,
                       download_keystroke_datasets, key_timings, keystroke_window_rows,
                       load_english_keystrokes, load_vietnamese_keystrokes, summarize)

REQUIRE_DRIVE = True       # xem ô chữ ở trên: đặt False chỉ khi cố tình chạy thử, chấp nhận mất kết quả
REQUIRE_FULL_VI = True     # dừng nếu bộ tiếng Việt chưa đủ 45 người (đêm 02/12/2026 chỉ có 21 — xem mục 2)

OUT, ON_DRIVE = Path("/content/examguard"), False
try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT, ON_DRIVE = Path("/content/drive/MyDrive/examguard"), True
except Exception as e:  # chạy ngoài Colab
    print("Không mount được Drive:", e)
if REQUIRE_DRIVE and not ON_DRIVE:
    raise SystemExit("DỪNG: chưa mount được Drive. Kết quả sẽ nằm ở /content và mất sạch khi runtime chết. "
                     "Chạy lại ô này rồi bấm cho phép, hoặc đặt REQUIRE_DRIVE = False nếu chỉ chạy thử.")
DATA = Path("/content/data") if Path("/content").exists() else Path("data")
RUN = OUT / "keystroke_overnight"          # cố định, KHÔNG theo thời điểm — nhờ vậy chạy lại là tiếp tục
RUN.mkdir(parents=True, exist_ok=True)     # tạo luôn cả OUT; thư mục job đặt ở mục 2 (cần biết dữ liệu trước)

BUDGET_HOURS = 9.0         # hết giờ thì dừng sạch; chạy lại ô mục 5 để tiếp
JOB_TIMEOUT_MIN = 25       # một job quá giờ này bị cắt, ghi lỗi, chạy tiếp
SEEDS = (0, 1, 2)

FOLDS = 5
XGB_ROUNDS = 300
NN_EPOCHS = 40
MAXLEN = 120               # 120 cửa sổ × 2 giây = 4 phút mỗi câu trả lời
POS = {"P", "T", "FP", "FT"}        # gian lận = có hỗ trợ LLM
KFEATS = [f for f in FEATURES if MOD_OF[f] == "keystroke"]
KSCALE = SCALES[MOD_SLICES["keystroke"]]    # lấy từ feature_schema.json, không chép tay
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("Thiết bị:", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU")
print("Thư mục kết quả:", RUN)
print("Bảng kết quả:", RUN / "results_keystroke_overnight.csv")
print("Dữ liệu thô (tạm, không cần giữ):", DATA)

# %% [markdown]
# ## 2. Dữ liệu
# Tải hai bộ (bỏ qua nếu đã có) rồi cắt cửa sổ 2 giây cho **từng giá trị `warmup_s`**, cache ra parquet. Nhờ cache,
# 72 job chỉ cắt cửa sổ đúng 2 lần.
#
# **Ô này cũng là cổng chặn dữ liệu thiếu.** Lần chạy 02/12/2026 train trọn một đêm trên `User1`…`User21` —
# 21/45 người — vì `gdown` cũ dừng ở 50 file mà không báo lỗi; bộ tiếng Anh thì mất hẳn phần Buffalo nên 97%
# mẫu `en` là SBU. Cả hai lỗi đều **không** làm job nào fail, chỉ làm mọi con số nhỏ đi một cách im lặng. Nay
# `REQUIRE_FULL_VI` dừng hẳn notebook nếu còn thiếu người.

# %%
VI_DIR, EN_DIR = download_keystroke_datasets(DATA)
samples = load_vietnamese_keystrokes(VI_DIR) + load_english_keystrokes(EN_DIR)
assert samples, f"Chưa có dữ liệu nhịp gõ nào trong {DATA}. Xem cảnh báo ở trên."
meta = pd.DataFrame([{"lang": s["lang"], "user": s["user"], "label": s["label"]} for s in samples])
print(meta.groupby(["lang", "label"]).agg(samples=("user", "size"), users=("user", "nunique")))
en_sources = collections.Counter(s.get("source", "?") for s in samples if s["lang"] == "en")
print("Nguồn tiếng Anh:", dict(en_sources))
n_vi_users = int(meta[meta.lang == "vi"].user.nunique())
if n_vi_users < VI_USERS_EXPECTED:
    msg = (f"Bộ tiếng Việt chỉ có {n_vi_users}/{VI_USERS_EXPECTED} người. Đây là bộ DUY NHẤT có câu trả lời "
           "LLM thật, nên chạy tiếp là tốn một đêm cho số không so sánh được. Nâng cấp gdown "
           "(`pip install --upgrade gdown`, khởi động lại runtime) hoặc 'Add shortcut to Drive' cho "
           "VI_DRIVE_FOLDER, xóa thư mục Attack4 cũ rồi chạy lại ô này. Cố tình chạy thiếu: REQUIRE_FULL_VI = False.")
    if REQUIRE_FULL_VI:
        raise SystemExit("DỪNG: " + msg)
    print("⚠️", msg)
if "buffalo" not in en_sources:
    print("⚠️ Thiếu phần Buffalo: bộ 'en' gần như chỉ còn SBU.")

# Dấu vân tay dữ liệu vào. Cơ chế "chạy lại = tiếp tục" nhận job đã xong theo id, nên nếu id không phụ thuộc
# dữ liệu thì tải thêm người xong chạy lại sẽ **giữ nguyên** kết quả cũ đo trên dữ liệu thiếu — im lặng và sai.
# Đưa dấu vân tay vào tên thư mục job và tên cache: dữ liệu đổi thì mọi job là job mới, số cũ nằm lại thư mục cũ.
DATA_SIG = hashlib.sha1(json.dumps({"n": len(samples), "users": sorted(set(meta.user)),
                                    "labels": sorted(collections.Counter(meta.label).items())},
                                   sort_keys=True).encode()).hexdigest()[:8]
JOBS = RUN / f"jobs-{DATA_SIG}"
JOBS.mkdir(parents=True, exist_ok=True)
print(f"Dấu vân tay dữ liệu: {DATA_SIG} -> {JOBS}")
if (RUN / "jobs").is_dir():
    print("Ghi chú:", RUN / "jobs", "là kết quả của lần chạy trước khi có dấu vân tay"
          " (đêm 02/12/2026, 21/45 người) — xóa được, không ô nào đọc nó nữa.")

_WIN: dict[int, pd.DataFrame] = {}


def windows(warmup_s: int) -> pd.DataFrame:
    """Cửa sổ 2 giây với đoạn khởi động `warmup_s`; cache trên Drive để lần chạy sau không cắt lại."""
    if warmup_s in _WIN:
        return _WIN[warmup_s]
    cache = RUN / f"keystroke_windows_{DATA_SIG}_w{warmup_s}.parquet"
    if cache.exists():
        _WIN[warmup_s] = pd.read_parquet(cache)
    else:
        _WIN[warmup_s] = pd.DataFrame(keystroke_window_rows(samples, warmup_s=warmup_s, epsilon=float("inf")))
        _WIN[warmup_s].to_parquet(cache)
        print("Đã cắt và lưu", cache.name, _WIN[warmup_s].shape)
    return _WIN[warmup_s]


legacy = OUT / "keystroke_windows.parquet"      # notebook 03/04 đọc file này
if not legacy.exists():
    windows(20).to_parquet(legacy)              # warmup_s=20: khớp notebook 01
    print("Đã tạo", legacy, "(notebook 03/04 cần)")
else:
    print(legacy.name, "đã có — giữ nguyên, không ghi đè. Nếu file đó sinh ra từ lần tải thiếu dữ liệu thì"
          " xóa đi rồi chạy lại ô này (notebook 03/04 đọc nó).")

# %% [markdown]
# ### 2b. Chẩn đoán: FP/FT là né tránh thật hay chỉ là dấu vết của công cụ sinh dữ liệu?
# Đêm đầu cho hai con số **không thể cùng đúng** theo nghĩa "mô hình học được cách chống né tránh": mô hình
# chưa từng thấy FP/FT chấm chúng *thấp hơn cả câu thật* (AUC B-vs-FP = 0,03 với `tcn` — tức đảo dấu gần như
# hoàn hảo), còn khi cho FP/FT vào huấn luyện thì AUC vọt lên 0,99 trong khi điểm của `T` lại **tụt**
# (tcn: T 0,78 → 0,50). Dáng đó là dáng của một **dấu vết công cụ** — timestamp bị lượng tử hóa, dwell ≤ 0,
# nhịp quá đều — chứ không phải năng lực phân biệt hành vi.
#
# Ô này in bằng chứng để kết luận. Nếu FP/FT lệch khỏi B/P/T ở **độ phân giải đồng hồ** hoặc ở dwell thô, thì
# con số 0,99 **không được** báo cáo như kết quả chống né tránh — nó chỉ nói "nhận ra file tấn công", và cột
# `B,P,T,FP,FT` ở mục 6b phải ghi rõ là như vậy.

# %%
vi_samples = [s for s in samples if s["lang"] == "vi"]
if vi_samples:
    print("— Mức sự kiện (timestamp thô, ms):")
    print(f"{'nhãn':<6}{'mẫu':>6}{'phím':>8}{'dwell p50':>11}{'flight p50':>12}"
          f"{'dwell<=0':>10}{'t nguyên':>10}{'bước nhỏ nhất':>15}")
    for lab in ("B", "P", "T", "FP", "FT"):
        evs = [s["events"] for s in vi_samples if s["label"] == lab]
        d_all, f_all, t_all = [], [], []
        for e in evs:
            d, f, _, _ = key_timings(e)
            d_all += d
            f_all += [x for x in f if 0 < x < 5000]
            t_all += [x[0] for x in e]
        if not d_all or not f_all:
            continue
        t = np.unique(np.asarray(t_all, float))
        step = float(np.diff(t).min()) if len(t) > 1 else float("nan")
        print(f"{lab:<6}{len(evs):>6}{len(d_all):>8}{np.median(d_all):>11.1f}{np.median(f_all):>12.1f}"
              f"{np.mean(np.asarray(d_all) <= 0):>9.1%}{np.mean(np.isclose(t % 1, 0)):>10.1%}{step:>15.3f}")
    print("\n— Mức cửa sổ (đúng những gì mô hình nhận, warmup 60):")
    wv = windows(60)
    wv = wv[wv.lang == "vi"]
    cols = KFEATS + [c for c in ("_dwell_ms", "_flight_ms") if c in wv.columns]
    print(wv.groupby("label")[cols].mean().round(3).to_string())
    print("\nĐọc bảng: cột nào lệch hẳn ở FP/FT mà B/P/T không có -> dấu vết công cụ, không phải né tránh.")

# %% [markdown]
# ## 3. Ba mô hình
# Cùng một giao diện `fit_predict(cfg, Xtr, ytr, Xte)` để vòng chạy không cần biết đang dùng mô hình nào.
# `xgb` nhận đặc trưng tổng hợp mỗi câu trả lời; `tcn`/`gru` nhận chuỗi cửa sổ 10 chiều — **đúng thứ mô hình hợp
# nhất ở notebook 03 nhận**.

# %%
from torch import nn

_STORE: dict[tuple, dict] = {}


def store(warmup_s: int, kind: str) -> dict:
    """Mảng đã sẵn sàng cho mô hình, một dòng = một câu trả lời. kind='agg' cho xgb, 'seq' cho mạng chuỗi."""
    key = (warmup_s, kind)
    if key in _STORE:
        return _STORE[key]
    w = windows(warmup_s)
    g = w.groupby("sample")
    first = g[["lang", "user", "label"]].first()
    if kind == "agg":
        agg = g[KFEATS].agg(["mean", "std", "median"]).fillna(0)
        agg.columns = [f"{a}_{b}" for a, b in agg.columns]
        agg["n_windows"] = g.size()
        X = agg.values.astype(np.float32)
    else:
        seqs = []
        for _, gg in g:
            x = np.clip(gg.sort_values("t")[KFEATS].values.astype(np.float32) / KSCALE, -5, 5)[:MAXLEN]
            pad = np.zeros((MAXLEN, len(KFEATS)), np.float32)
            pad[:len(x)] = x
            seqs.append(pad)
        X = np.stack(seqs)
    _STORE[key] = {"X": X, "y": first.label.isin(POS).astype(int).values, "user": first.user.values,
                   "label": first.label.values, "lang": first.lang.values}
    return _STORE[key]


class TCN(nn.Module):
    """Tích chập giãn nở + trung bình theo thời gian (bản ở notebook 01)."""

    def __init__(self, d_in: int, d: int = 48):
        super().__init__()
        layers, c = [], d_in
        for dil in (1, 2, 4, 8):
            layers += [nn.Conv1d(c, d, 3, padding=dil, dilation=dil), nn.GELU(), nn.Dropout(0.1)]
            c = d
        self.net = nn.Sequential(*layers)
        self.out = nn.Linear(d, 1)

    def forward(self, x):                       # [B, T, F]
        mask = (x.abs().sum(-1, keepdim=True) > 0).float()
        h = self.net(x.transpose(1, 2)).transpose(1, 2) * mask
        return self.out(h.sum(1) / mask.sum(1).clamp(min=1)).squeeze(-1)


class SeqGRU(nn.Module):
    """GRU **nhân quả** + max theo thời gian — giống cách server chấm: điểm từng cửa sổ, cờ phiên là mức cao nhất."""

    def __init__(self, d_in: int, d: int = 48):
        super().__init__()
        self.gru = nn.GRU(d_in, d, batch_first=True)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        mask = x.abs().sum(-1) > 0
        h, _ = self.gru(x)
        logit = self.out(h).squeeze(-1).masked_fill(~mask, -1e4)
        return logit.max(dim=1).values


def _fit_nn(kind: str, X, y, seed: int):
    torch.manual_seed(seed)
    m = (TCN if kind == "tcn" else SeqGRU)(X.shape[-1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    Xt = torch.tensor(X, device=DEV)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV)
    pos_w = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3), dtype=torch.float32, device=DEV)
    for _ in range(NN_EPOCHS):
        m.train()
        for idx in torch.randperm(len(Xt), device=DEV).split(64):
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[idx]), yt[idx], pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m.eval()


def fit_predict(cfg: dict, Xtr, ytr, Xte) -> np.ndarray:
    if cfg["model"] == "xgb":
        from xgboost import XGBClassifier
        kw = dict(n_estimators=XGB_ROUNDS, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  random_state=cfg["seed"], eval_metric="logloss", tree_method="hist")
        try:
            clf = XGBClassifier(device=DEV, **kw).fit(Xtr, ytr)
        except Exception as e:                  # bản xgboost cũ không có tham số device
            print("   xgboost GPU không dùng được (", e, ") -> CPU", sep="")
            clf = XGBClassifier(**kw).fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1]
    m = _fit_nn(cfg["model"], Xtr, ytr, cfg["seed"])
    with torch.no_grad():
        return torch.sigmoid(m(torch.tensor(Xte, device=DEV))).cpu().numpy()

# %% [markdown]
# ## 4. Một job = một lần đánh giá
# Chia **theo người** (GroupKFold trên danh sách người, không ai vừa huấn luyện vừa kiểm tra). Fold kiểm tra giữ
# **mọi nhãn** của người đó, kể cả FP/FT không có trong tập huấn luyện — nhờ vậy một lần chạy cho cả bảng chính và
# bảng chống né tránh. Cấu hình chéo ngôn ngữ thì huấn luyện trọn một ngôn ngữ, kiểm tra trọn ngôn ngữ kia.

# %%
def evaluate(cfg: dict):
    st = store(cfg["warmup_s"], "agg" if cfg["model"] == "xgb" else "seq")
    X, y, user, label, lang = st["X"], st["y"], st["user"], st["label"], st["lang"]
    tl = cfg["train_labels"].split(",")
    if "->" in cfg["setting"]:
        a, b = cfg["setting"].split("->")
        tr, te = (lang == a) & np.isin(label, tl), lang == b
        if not tr.any() or not te.any():
            raise RuntimeError(f"thiếu dữ liệu cho {cfg['setting']}")
        return y[te], fit_predict(cfg, X[tr], y[tr], X[te]), user[te], label[te]
    sel = np.ones(len(y), bool) if cfg["setting"] == "all" else (lang == cfg["setting"])
    users = np.array(sorted(set(user[sel])))
    if len(users) < 2:
        raise RuntimeError(f"chỉ có {len(users)} người cho {cfg['setting']}")
    parts = []
    for tr_u, te_u in GroupKFold(n_splits=min(FOLDS, len(users))).split(users, groups=users):
        held = np.isin(user, users[te_u])
        te, tr = sel & held, sel & ~held & np.isin(label, tl)
        parts.append((y[te], fit_predict(cfg, X[tr], y[tr], X[te]), user[te], label[te]))
    return tuple(np.concatenate(p) for p in zip(*parts))


def rows_from(y, s, label) -> list[dict]:
    """Bảng chính (B vs P+T) và từng nhãn riêng (B vs P / T / FP / FT)."""
    out = []
    for name, keep in [("B vs P+T", ["B", "P", "T"])] + [(f"B vs {t}", ["B", t]) for t in ("P", "T", "FP", "FT")]:
        m = np.isin(label, keep)
        if m.sum() < 20 or not 0 < y[m].sum() < m.sum():
            continue
        out.append({"test": name, **summarize(y[m], s[m])})
    return out


CONFIGS = []
for model in ("xgb", "tcn", "gru"):
    for setting in ("vi", "en", "all", "vi->en", "en->vi"):
        CONFIGS.append({"model": model, "setting": setting, "train_labels": "B,P,T", "warmup_s": 60})
    CONFIGS.append({"model": model, "setting": "vi", "train_labels": "B,P,T,FP,FT", "warmup_s": 60})  # né tránh
    CONFIGS.append({"model": model, "setting": "all", "train_labels": "B,P,T", "warmup_s": 20})       # ablation khởi động
    CONFIGS.append({"model": model, "setting": "vi", "train_labels": "B,P,T", "warmup_s": 20})        # ...và trên chính bộ Việt


def job_list() -> list[dict]:
    """Seed ở vòng NGOÀI: xong một seed cho mọi cấu hình rồi mới sang seed sau."""
    jobs = []
    for seed in SEEDS:
        for cfg in CONFIGS:
            c = {**cfg, "seed": seed}
            jobs.append({"id": hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12], **c})
    return jobs


JOB_LIST = job_list()
print(len(JOB_LIST), "job;", len({j["id"] for j in JOB_LIST}), "id khác nhau (phải bằng nhau)")

# %% [markdown]
# ## 5. Vòng chạy xuyên đêm
# **Ô này là ô duy nhất cần chạy lại sau khi mất kết nối** (sau khi chạy lại các ô trên cho có biến).
# Job đã xong bị bỏ qua. Muốn chạy lại một job lỗi thì xóa file JSON của nó trong `jobs/`.

# %%
class _Timeout(Exception):
    pass


def _ring(signum, frame):
    raise _Timeout()


def with_timeout(fn, minutes: float):
    """Cắt một job quá giờ. Nền tảng không có SIGALRM (Windows) thì chạy không có đồng hồ."""
    try:
        signal.signal(signal.SIGALRM, _ring)
        signal.setitimer(signal.ITIMER_REAL, minutes * 60)
    except (AttributeError, ValueError):
        return fn()
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def save_job(job_id: str, payload: dict) -> None:
    """Ghi nguyên tử (tmp -> replace) và thử lại một lần: Drive thỉnh thoảng lỗi I/O."""
    p, tmp = JOBS / f"{job_id}.json", JOBS / f"{job_id}.tmp"
    for attempt in (1, 2):
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, p)
            return
        except OSError as e:
            print("   ! ghi Drive lỗi:", e, "— thử lại sau 5 giây" if attempt == 1 else "— BỎ QUA job này", flush=True)
            time.sleep(5)


def run_queue() -> None:
    done = {p.stem for p in JOBS.glob("*.json")}
    pending = [j for j in JOB_LIST if j["id"] not in done]
    print(f"{len(done)}/{len(JOB_LIST)} job đã xong, còn {len(pending)}. Ngân sách {BUDGET_HOURS} giờ.", flush=True)
    deadline, elapsed_log = time.time() + BUDGET_HOURS * 3600, []
    for n, job in enumerate(pending, 1):
        left = deadline - time.time()
        if left < 180:          # dưới 3 phút thì đừng khởi động job mới: bị cắt giữa đường sẽ ghi thành lỗi
            print("Hết ngân sách giờ — dừng sạch. Chạy lại ô này để tiếp.", flush=True)
            return
        cfg = {k: v for k, v in job.items() if k != "id"}
        tag = f"{cfg['model']:<4} {cfg['setting']:<7} {cfg['train_labels']:<13} w{cfg['warmup_s']} seed{cfg['seed']}"
        eta = f"~{np.median(elapsed_log) * (len(pending) - n + 1) / 60:.0f} phút nữa" if elapsed_log else "chưa rõ"
        print(f"[{n}/{len(pending)}] {tag} | còn {left / 3600:.1f} giờ ngân sách, {eta}", flush=True)
        t0 = time.time()
        try:
            y, s, user, label = with_timeout(lambda: evaluate(cfg), min(JOB_TIMEOUT_MIN, left / 60))
            payload = {"cfg": cfg, "status": "done", "elapsed_s": round(time.time() - t0, 1),
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows_from(y, s, label),
                       "scores": {"y": y.tolist(), "s": [round(float(v), 6) for v in s],
                                  "user": user.tolist(), "label": label.tolist()}}
            top = next((r for r in payload["rows"] if r["test"] == "B vs P+T"), {})
            print(f"      xong {payload['elapsed_s']:.0f}s | AUC {top.get('auc', float('nan'))}"
                  f" | recall@1% {top.get('recall@fpr1%', float('nan'))}", flush=True)
        except KeyboardInterrupt:
            print("Bạn đã dừng. Job đang chạy không được ghi; chạy lại ô này để tiếp.", flush=True)
            return
        except BaseException as e:              # kể cả _Timeout: ghi lỗi rồi chạy tiếp
            payload = {"cfg": cfg, "status": "error", "elapsed_s": round(time.time() - t0, 1),
                       "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": [],
                       "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
            print("      LỖI:", payload["error"], flush=True)
        save_job(job["id"], payload)
        elapsed_log.append(payload["elapsed_s"])
    print("Hết hàng đợi.", flush=True)


run_queue()

# %% [markdown]
# ## 6. Gom kết quả
# Đọc lại toàn bộ `jobs/*.json` — chạy được ngay cả khi hàng đợi mới xong một phần.

# %%
recs, bad = [], []
for p in sorted(JOBS.glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    cols = {k: d["cfg"][k] for k in ("model", "setting", "train_labels", "warmup_s", "seed")}
    if d["status"] != "done":
        bad.append({**cols, "error": d.get("error", "")})
    for r in d.get("rows", []):
        recs.append({**cols, **r})
res = pd.DataFrame(recs, columns=["model", "setting", "train_labels", "warmup_s", "seed", "test",
                                 "n", "pos", "auc", "ap", "recall@fpr1%", "recall@fpr5%"])
res.insert(0, "data_sig", DATA_SIG)
res.to_csv(RUN / "results_keystroke_overnight.csv", index=False)
print(len(res), "dòng kết quả ->", RUN / "results_keystroke_overnight.csv")
if bad:
    print("\nJob lỗi (xóa file JSON tương ứng để chạy lại):")
    print(pd.DataFrame(bad).to_string(index=False))


def table(sub: pd.DataFrame, index: str, metric: str = "auc") -> pd.DataFrame:
    """Trung bình ± lệch chuẩn giữa các seed."""
    if sub.empty:
        return pd.DataFrame()
    g = sub.groupby([index, "model"])[metric].agg(["mean", "std", "size"])
    return g.apply(lambda r: f"{r['mean']:.3f} ± {0 if pd.isna(r['std']) else r['std']:.3f} (n={int(r['size'])})",
                   axis=1).unstack("model")


# %% [markdown]
# ### 6a. Bảng chính — AUC theo cấu hình × mô hình (`warmup_s=60`, huấn luyện B/P/T)

# %%
main = res[(res.warmup_s == 60) & (res.train_labels == "B,P,T") & (res.test == "B vs P+T")]
print(table(main, "setting"))
print("\nrecall @ FPR 1%:")
print(table(main, "setting", "recall@fpr1%"))

# %% [markdown]
# ### 6b. Chống né tránh — FP/FT là câu trả lời LLM đã bị thao túng nhịp gõ
# Cột `train_labels`: `B,P,T` = mô hình **chưa từng thấy** kiểu né tránh; `B,P,T,FP,FT` = đã thấy khi huấn luyện.
# Mức tụt giữa "B vs T" và "B vs FT" chính là lý do cần hợp nhất nhiều phương thức (C1) chứ không chỉ nhịp gõ.

# %%
ev = res[(res.setting == "vi") & (res.warmup_s == 60) & (res.test != "B vs P+T")]
if not ev.empty:
    print(ev.pivot_table(index=["train_labels", "test"], columns="model", values="auc", aggfunc="mean").round(3))

# %% [markdown]
# ### 6c. Ablation đoạn khởi động — 20 s (notebook 01) so với 60 s (trình duyệt thật)
# Nếu 60 s kém hơn rõ rệt thì số của notebook 01 **không** chuyển sang production được như hiện trạng: phải hoặc
# hạ `warmup_s` trong `features.ts` + `feature_schema.json`, hoặc chấp nhận mức thấp hơn. Chênh trong khoảng dao
# động giữa các seed thì bỏ qua trục này.
#
# **Đọc dòng `vi`, không phải dòng `all`**: 81% mẫu của `all` là SBU (chép đoạn văn cho sẵn), nên `all` gần như
# chỉ nói về bộ tiếng Anh. Lần chạy 02/12/2026 chỉ có `all` và cho 0,879/0,900/0,892 (20 s) so với
# 0,881/0,897/0,886 (60 s) — bằng nhau trong dao động seed, nhưng chưa trả lời cho bộ tiếng Việt.

# %%
abl = res[res.setting.isin(["all", "vi"]) & (res.train_labels == "B,P,T") & (res.test == "B vs P+T")]
if not abl.empty:
    print(abl.pivot_table(index=["setting", "warmup_s"], columns="model", values="auc",
                          aggfunc=["mean", "std"]).round(3))

# %% [markdown]
# ## 7. So sánh có khoảng tin cậy
# AUC trung bình giữa 3 seed chưa nói mô hình chuỗi **thật sự** hơn baseline: các câu trả lời của cùng một người
# không độc lập. Ô này lấy mẫu lại **theo người** để tính hiệu AP kèm khoảng tin cậy 95% (`bootstrap_ap_diff`),
# trên chính điểm thô đã lưu của seed 0.

# %%
def scores_of(model: str, setting: str = "all", train_labels: str = "B,P,T", warmup_s: int = 60, seed: int = 0):
    want = {"model": model, "setting": setting, "train_labels": train_labels, "warmup_s": warmup_s, "seed": seed}
    for p in sorted(JOBS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d["status"] == "done" and d["cfg"] == want:
            return d["scores"]
    return None


base = scores_of("xgb")
for cand in ("tcn", "gru"):
    sc = scores_of(cand)
    if base is None or sc is None:
        print(f"Chưa đủ job để so {cand} với xgb")
        continue
    if base["label"] != sc["label"] or base["user"] != sc["user"]:
        print("Thứ tự mẫu khác nhau giữa hai job — bỏ qua so sánh")  # chỉ xảy ra nếu đổi FOLDS giữa các lần chạy
        continue
    keep = np.isin(base["label"], ["B", "P", "T"])
    d = bootstrap_ap_diff(np.array(base["y"])[keep], np.array(sc["s"])[keep], np.array(base["s"])[keep],
                          np.array(base["user"])[keep])
    verdict = "hơn rõ rệt" if d["lo"] > 0 else "kém rõ rệt" if d["hi"] < 0 else "CHƯA kết luận được"
    print(f"AP({cand}) - AP(xgb) = {d['diff']:+.4f}  [{d['lo']:+.4f}, {d['hi']:+.4f}] -> {verdict}")

# %% [markdown]
# ## 8. TÓM TẮT
# Ô này in khối văn bản để sao chép sang bài báo / báo cáo. Chỉ in những gì đã chạy xong.

# %%
lines = [f"Nhịp gõ (C1) — {len(res)} dòng kết quả từ {len({p.stem for p in JOBS.glob('*.json')})}/{len(JOB_LIST)} job,"
         f" {len(SEEDS)} seed, chia theo người.",
         f"Dữ liệu: {meta.lang.value_counts().to_dict()} câu trả lời; "
         f"{meta.groupby('lang').user.nunique().to_dict()} người."]
if not main.empty:
    # Bảng chính của bài báo là BỘ TIẾNG VIỆT: chỉ bộ đó có câu trả lời LLM thật. Ở bộ tiếng Anh, "T" là
    # chép một đoạn văn cho sẵn, nên AUC cao ở đó phần lớn là "phát hiện người đang chép chính tả".
    vi_main = main[main.setting == "vi"]
    if not vi_main.empty:
        g = vi_main.groupby("model").auc.agg(["mean", "std"]).sort_values("mean", ascending=False)
        top_model = g.index[0]
        r1 = vi_main[vi_main.model == top_model]["recall@fpr1%"].mean()
        sd = 0 if pd.isna(g["std"].iloc[0]) else g["std"].iloc[0]
        lines.append(f"Bảng chính (bộ tiếng Việt — bộ duy nhất có câu trả lời LLM thật, "
                     f"{int(meta[meta.lang == 'vi'].user.nunique())} người): {top_model} — "
                     f"AUC {g['mean'].iloc[0]:.3f} ± {sd:.3f}, recall@FPR1% {r1:.3f}.")
        gru = vi_main[vi_main.model == "gru"]
        if not gru.empty:
            lines.append(f"Dạng server đang chấm (gru, nhân quả + max theo cửa sổ): AUC {gru.auc.mean():.3f} "
                         f"— so với {g['mean'].iloc[0]:.3f} của {top_model} trên cùng dữ liệu.")
    en_main = main[main.setting == "en"]
    if not en_main.empty:
        lines.append(f"Bộ tiếng Anh: AUC {en_main.auc.mean():.3f} — nhưng nhãn T ở bộ này là CHÉP ĐOẠN VĂN CHO "
                     "SẴN, không phải trả lời có LLM. Không dùng làm số headline.")
    for s in ("vi->en", "en->vi"):
        sub = main[main.setting == s]
        if not sub.empty:
            lines.append(f"Chéo ngôn ngữ {s}: AUC {sub.auc.mean():.3f} (cao = đặc trưng không phụ thuộc ngôn ngữ).")
if not ev.empty:
    t = ev[ev.train_labels == "B,P,T"].groupby("test").auc.mean()
    if {"B vs T", "B vs FT"} <= set(t.index):
        lines.append(f"Né tránh: AUC B-vs-T {t['B vs T']:.3f} -> B-vs-FT {t['B vs FT']:.3f} khi chưa thấy kiểu né tránh.")
if not abl.empty:
    av = abl[abl.setting == "vi"]
    on = "bộ Việt" if not av.empty else "all, 81% là SBU"
    a = (av if not av.empty else abl).groupby("warmup_s").auc.mean()
    if {20, 60} <= set(a.index):
        lines.append(f"Đoạn khởi động ({on}): AUC {a[20]:.3f} (20 s, như notebook 01) so với "
                     f"{a[60]:.3f} (60 s, như trình duyệt).")
lines += ["Cảnh báo: AUC cao khi huấn luyện CÙNG FP/FT (mục 6b) rất có thể là nhận ra dấu vết công cụ sinh dữ "
          "liệu tấn công, không phải chống né tránh — xem ô chẩn đoán 2b trước khi báo cáo.",
          "Chưa có: FP/FT chỉ có ở bộ tiếng Việt, nên số chống né tránh không có bản tiếng Anh.",
          "Chưa có: cả hai bộ đều không phải phiên thi thật, nên KHÔNG suy ra tỉ lệ báo nhầm mức phiên từ đây.",
          "Giấy phép: README của hai repo không ghi license — phải hỏi tác giả trước khi công bố số liệu."]
print("\n".join("- " + x if i else x for i, x in enumerate(lines)))

# %% [markdown]
# ## 9. Treo máy qua đêm — những điều đã gặp
# - **Tab trình duyệt**: Colab ngắt phiên khi tab đóng hoặc máy ngủ. Trên Colab Pro bật *Runtime → Background
#   execution*; không có thì để máy không ngủ và giữ tab mở.
# - **Mất kết nối**: chạy lại các ô mục 1 → 4 (nhanh, dữ liệu đã cache trên Drive) rồi ô mục 5. Mất nhiều nhất một job.
# - **Tải thiếu dữ liệu mà không có lỗi nào**: đêm 02/12/2026 chạy đủ 63/63 job, 0 lỗi, nhưng chỉ có 21/45
#   người của bộ tiếng Việt (gdown cũ dừng ở 50 file) và mất hẳn phần Buffalo của bộ tiếng Anh. Nay mục 2 chặn
#   việc đó. Bài học chung: một đêm "chạy sạch" **không** có nghĩa là dữ liệu vào đã đủ — đọc bảng ở mục 2 trước.
# - **Hết ngân sách giờ**: `BUDGET_HOURS` chỉ dừng *giữa* hai job, nên tổng thời gian có thể vượt tối đa một job
#   (≤ `JOB_TIMEOUT_MIN` phút).
# - **Không có gì đụng tới `backend/models/`.** Nhịp gõ đi vào hệ thống thật qua notebook 03; notebook này chỉ chọn
#   cấu hình và lấy số liệu cho bài báo.
