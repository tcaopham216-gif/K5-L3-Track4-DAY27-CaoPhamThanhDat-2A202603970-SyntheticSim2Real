"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np
from lib.model import DetectorHead, train_detector_head
from starter import curation, label_trust, sim_adapt
from starter.audit import _binary_prf


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = int(m.sum())
        if count:
            ece += count / n * abs(float(y[m].mean()) - float(p[m].mean()))
    return ece


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha phải nằm trong [0.0, 0.95]")
    budget = len(real_y)
    if alpha == 0.0 or not len(synth_y):
        return real_X.copy(), real_y.copy(), np.ones(budget)
    weights = np.concatenate((
        np.full(budget, 1.0 - alpha),
        np.full(len(synth_y), alpha * budget / len(synth_y)),
    ))
    return np.concatenate((real_X, synth_X)), np.concatenate((real_y, synth_y)), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    def day_guard(row):
        return row.get("day_clear_f1", row["day_clear_recall"])

    baseline = min(sweep_rows, key=lambda row: row["alpha"])
    baseline_guard = day_guard(baseline)
    min_guard = baseline_guard - max_day_drop
    min_recall = baseline["day_clear_recall"] - max_day_drop
    eligible, rejected = [], []
    for row in sweep_rows:
        if day_guard(row) + 1e-12 >= min_guard and row["day_clear_recall"] + 1e-12 >= min_recall:
            eligible.append(row)
        else:
            rejected.append(row["alpha"])
    best_recall = max(row["night_rain_recall"] for row in eligible)
    best = min(
        (row for row in eligible if best_recall - row["night_rain_recall"] <= 1e-9),
        key=lambda row: row["alpha"],
    )
    return {
        "selected_alpha": best["alpha"],
        "baseline_day_clear_f1": baseline_guard,
        "min_allowed_day_clear_f1": min_guard,
        "selected_night_rain_recall": best["night_rain_recall"],
        "selected_day_clear_f1": day_guard(best),
        "selected_day_clear_recall": best["day_clear_recall"],
        "eligible_alphas": [row["alpha"] for row in eligible],
        "rejected_alphas": rejected,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    slice_ids = np.asarray(slice_ids)
    night = slice_ids == 3
    day_negative = (slice_ids == 0) & (y_true == 0)
    rows = []
    for step in range(3, 18):
        threshold = step / 20
        predicted = y_prob >= threshold
        night_metrics = _binary_prf(y_true[night], predicted[night])
        rows.append({
            "threshold": threshold,
            "night_rain_f1": night_metrics["f1"],
            "night_rain_recall": night_metrics["recall"],
            "day_clear_fpr": float(predicted[day_negative].mean()) if day_negative.any() else 0.0,
        })
    feasible = [row for row in rows if row["day_clear_fpr"] <= max_day_fpr]
    if not feasible:
        lowest_fpr = min(row["day_clear_fpr"] for row in rows)
        feasible = [row for row in rows if row["day_clear_fpr"] == lowest_fpr]
    best_f1 = max(row["night_rain_f1"] for row in feasible)
    return min(
        (row for row in feasible if best_f1 - row["night_rain_f1"] <= 1e-9),
        key=lambda row: (round(abs(row["threshold"] - 0.5), 2), row["threshold"]),
    )


def _calibrate_head(head, X, y):
    """Điều chỉnh độ tự tin bằng log-loss có phạt, trên dữ liệu thật."""
    logits = np.clip(X @ head.w + head.b, -35.0, 35.0)
    best = (float("inf"), 1.0, 0.0)
    for scale in (0.8, 1.0, 1.25, 1.6):
        for offset in (-0.4, -0.2, 0.0, 0.2, 0.4):
            z = logits * scale + offset
            loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
            loss += 0.01 * ((scale - 1.0) ** 2 + offset ** 2)
            if loss < best[0]:
                best = (loss, scale, offset)
    _, scale, offset = best
    return DetectorHead(w=head.w * scale, b=head.b * scale + offset)


def _recipe_threshold(y, probabilities, day, night, day_floor):
    """Chọn ngưỡng bằng F1 quanh ngưỡng để bớt nhạy với điểm biên."""
    thresholds = np.arange(5, 96) / 100.0
    nearby = thresholds[:, None] + np.array([-0.025, 0.0, 0.025])

    def f1_curve(mask):
        labels = y[mask] == 1
        predicted = probabilities[mask] >= nearby[:, :, None]
        tp = np.count_nonzero(predicted & labels, axis=2)
        denom = np.count_nonzero(predicted, axis=2) + np.count_nonzero(labels)
        return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)

    day_f1 = f1_curve(day).min(axis=1)
    night_f1 = f1_curve(night).mean(axis=1)
    scores = night_f1 - 12.0 * np.maximum(0.0, day_floor - day_f1)
    scores += 0.05 * day_f1 - 0.004 * np.abs(thresholds - 0.5)
    best = np.argmax(scores)
    return float(thresholds[best]), float(scores[best])


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    baseline = train_detector_head(real_train_X, real_train_y)
    if not len(real_val_y):
        return {"w": baseline.w, "b": baseline.b, "threshold": 0.5}

    trusted, _ = label_trust.filter_label_trust(gen_pack)
    clean_gen, _ = curation.dedup_and_decontaminate(gen_pack["emb"], trusted, real_val_X)
    gen_X, gen_y = gen_pack["emb"][clean_gen], gen_pack["label"][clean_gen]
    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    if len(sim_X) and len(real_unlabeled_nr):
        gap = sim_adapt.estimate_real_gap(sim_X, real_unlabeled_nr)
        sim_X = sim_adapt.apply_targeted_dr(sim_X, gap, seed=27, jitter_range=0.10)
    else:
        sim_X, sim_y = sim_X[:0], sim_y[:0]

    sources = [(features, labels) for features, labels in (
        (gen_X, gen_y),
        (sim_X, sim_y),
    ) if len(labels)]
    if len(sources) == 2:
        sources.append((np.concatenate((gen_X, sim_X)), np.concatenate((gen_y, sim_y))))

    day = real_val_slices == 0
    night = real_val_slices == 3
    base_prob = baseline.predict_proba(real_val_X)
    day_floor = _binary_prf(real_val_y[day], base_prob[day] >= 0.5)["f1"] - 0.02

    heads = [baseline]
    n_real = len(real_train_y)
    real_importance = np.where(real_train_slices == 3, 2.0, 1.0)
    for synth_X, synth_y in sources:
        counts = np.bincount(synth_y.astype(int), minlength=2)
        class_weights = np.clip(np.sqrt(len(synth_y) / (2 * np.maximum(counts, 1))), 0.65, 2.5)
        for alpha in (0.15, 0.30, 0.50, 0.70, 0.85):
            X, y, weights = make_same_budget_mix(real_train_X, real_train_y, synth_X, synth_y, alpha)
            weights[:n_real] *= real_importance / real_importance.mean() if n_real else 1.0
            synth_importance = class_weights[synth_y.astype(int)]
            weights[n_real:] *= synth_importance / synth_importance.mean()
            for reg in (1.0, 3.5, 10.0):
                heads.append(train_detector_head(X, y, weights, l2_reg=reg))

    best_score = -float("inf")
    for head in heads:
        calibrated = _calibrate_head(head, real_val_X, real_val_y)
        probabilities = calibrated.predict_proba(real_val_X)
        threshold, score = _recipe_threshold(real_val_y, probabilities, day, night, day_floor)
        ece = expected_calibration_error(real_val_y, probabilities)
        score -= 2.0 * max(0.0, ece - 0.05)
        if score > best_score:
            best_score = score
            result = {"w": calibrated.w, "b": calibrated.b, "threshold": threshold}
    return result
