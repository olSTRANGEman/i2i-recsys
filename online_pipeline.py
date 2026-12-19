import gc
import os
import time
import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in divide")

# ==================== КОНФИГ (HARDCODE) ====================
MODE = "val"  # "val" — проверка и бенчмарк на валидационном окне; "prod" — финальный сабмит answer.csv
MODEL_PATH = "catboost_ranker.cbm"

# Пути для MODE = "val"
VAL_CANDIDATES_PATH = "train_candidates.parquet"
VAL_META_PATH = "train_requests.parquet"
VAL_TARGETS_PATH = "train_targets.parquet"

# Пути для MODE = "prod"
PROD_CANDIDATES_PATH = "prod_candidates_snapshot.parquet"
PROD_META_PATH = "prod_requests_meta.parquet"
PROD_REQUESTS_PATH = "requests.parquet"
OUTPUT_SUBMISSION_PATH = "answer.csv"

TOP_K = 10
THREAD_COUNT = 4
BENCHMARK_SINGLE_N = 500  # 0 чтобы пропустить бенчмарк одиночных запросов
# ===========================================================

MULTI_KNN_WEIGHT = 0.6
MULTI_RP3_WEIGHT = 0.6
MULTI_STRONG_WEIGHT = 0.6

STAT_COLS = (
    "v_6h", "f_6h", "m_6h",
    "v_24h", "f_24h", "m_24h",
    "v_3d", "f_3d", "m_3d",
    "v_28d", "f_28d", "m_28d",
)
ANC_STAT_COLS = tuple(f"anc_{c}" for c in STAT_COLS) + ("anc_last_age_h", "anc_smart_pop")
META_FEATURE_COLS = ("anchor_hour", "u_group_items", "u_group_msgs") + ANC_STAT_COLS

FEATURE_COLS = [
    # Stage 1: kNN / RP3 / strong / источники / локация
    "knn_score", "knn_shrunk", "rp3_score",
    "multi_knn_score", "multi_rp3_score", "multi_knn_hits",
    "strong_knn_score", "strong_multi_knn_score",
    "knn_item_deg", "knn_item_strong_deg",
    "knn_combined", "rp3_combined", "strong_combined",
    "is_knn", "is_knn_primary", "is_user_hist", "is_pop_loc", "is_pop_fill",
    "same_location",
    # User-item история
    "u_item_views", "u_item_favs",
    "u_item_last_view_age_h", "u_item_last_fav_age_h", "u_item_last_age_h",
    # Свежесть и окна кандидата
    *STAT_COLS,
    "item_last_age_h", "smart_pop",
    # Конверсии и динамика кандидата
    "msg_per_view_6h", "msg_per_view_24h", "msg_per_view_3d", "msg_per_view_28d",
    "fav_per_view_24h", "fav_per_view_28d",
    "v_6h_vs_24h", "v_24h_vs_3d", "v_3d_vs_28d",
    # Контекст запроса и якоря
    *META_FEATURE_COLS,
    "anc_msg_per_view_28d",
    "pop_ratio_to_anc", "v28_ratio_to_anc", "m28_ratio_to_anc", "age_diff_to_anc_h",
    # Внутризапросные ранги, контекст и нормировки
    "req_uhist_cnt",
    "u_item_age_rank", "u_item_views_rank",
    "knn_rank", "rp3_comb_rank", "multi_rp3_rank", "strong_comb_rank",
    "pop_rank", "pop_rank_same_loc", "fresh_rank", "cr28_rank",
    "knn_rel", "rp3_comb_rel", "multi_rp3_rel", "pop_rel",
    "rp3_comb_z",
]

RAW_CAND_COLS = (
    "knn_score", "knn_shrunk", "rp3_score",
    "multi_knn_score", "multi_rp3_score", "multi_knn_hits",
    "strong_knn_score", "strong_multi_knn_score",
    "knn_item_deg", "knn_item_strong_deg",
    "is_knn", "is_knn_primary", "is_user_hist", "is_pop_loc", "is_pop_fill",
    "same_location",
    "u_item_views", "u_item_favs",
    "u_item_last_view_age_h", "u_item_last_fav_age_h", "u_item_last_age_h",
    *STAT_COLS,
    "item_last_age_h", "smart_pop",
)


def _rank_first_1d(arr, ascending=False):
    """Быстрый 1D ранг (method='first', na_option='bottom'), 1-в-1 с pandas rank."""
    n = len(arr)
    ranks = np.empty(n, dtype=np.float32)
    if n == 0:
        return ranks

    a = np.asarray(arr, dtype=np.float64)
    is_nan = np.isnan(a)
    if is_nan.all():
        ranks[:] = np.arange(1, n + 1, dtype=np.float32)
        return ranks

    key = a.copy()
    if ascending:
        key[is_nan] = np.inf
    else:
        key = -key
        key[is_nan] = np.inf

    order = np.argsort(key, kind="mergesort")
    ranks[order] = np.arange(1, n + 1, dtype=np.float32)
    return ranks


def _zscore_1d(arr):
    """Z-нормировка 1D массива (ddof=0)."""
    a = np.asarray(arr, dtype=np.float32)
    if len(a) == 0:
        return a
    mean = np.float32(np.mean(a))
    std = np.float32(np.std(a))
    if std > np.float32(1e-6):
        return ((a - mean) / std).astype(np.float32)
    return np.zeros_like(a, dtype=np.float32)


def compute_ranking_metrics(df, score_col, targets_by_req):
    """Считает честный NDCG@10 (все запросы), долю запросов с позитивом в пуле и условный NDCG@10."""
    discounts = 1.0 / np.log2(np.arange(2, 12))
    rids = df["request_id"].to_numpy()
    items = df["item_id"].to_numpy(dtype=np.int64)
    scores = df[score_col].to_numpy(dtype=np.float64)

    n = len(rids)
    if n == 0:
        return 0.0, 0.0, 0.0

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = rids[1:] != rids[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)

    ndcg_sum = 0.0
    ndcg_hit_sum = 0.0
    n_eval = 0
    n_with_pos = 0

    for s, e in zip(starts, ends):
        rid = str(rids[s])
        rel = targets_by_req.get(rid)
        if not rel:
            continue
        g_items = items[s:e]
        g_scores = scores[s:e]

        has_pos_in_pool = any(int(it) in rel for it in g_items)

        if len(g_scores) > 10:
            part = np.argpartition(-g_scores, 10)[:10]
            top_ord = part[np.argsort(-g_scores[part])]
        else:
            top_ord = np.argsort(-g_scores)

        top_items = g_items[top_ord]
        dcg = 0.0
        for pos_i, it in enumerate(top_items):
            if int(it) in rel:
                dcg += discounts[pos_i]
        idcg = float(np.sum(discounts[: min(10, len(rel))]))
        ndcg = dcg / idcg if idcg > 0 else 0.0

        ndcg_sum += ndcg
        n_eval += 1
        if has_pos_in_pool:
            ndcg_hit_sum += ndcg
            n_with_pos += 1

    mean_ndcg = ndcg_sum / n_eval if n_eval > 0 else 0.0
    hit_pool_rate = n_with_pos / n_eval if n_eval > 0 else 0.0
    cond_ndcg = ndcg_hit_sum / n_with_pos if n_with_pos > 0 else 0.0
    return mean_ndcg, hit_pool_rate, cond_ndcg


def add_features(df, req_meta_df):
    """Батчевый расчёт всех признаков внутри request_id (единый контракт офлайн/онлайн)."""
    meta_cols = ["request_id", *META_FEATURE_COLS]
    meta_clean = req_meta_df[meta_cols].copy()
    meta_clean["request_id"] = meta_clean["request_id"].astype(str)
    meta_clean = meta_clean.drop_duplicates("request_id", keep="last")

    out = df.copy()
    out["request_id"] = out["request_id"].astype(str)
    out = out.merge(meta_clean, on="request_id", how="left")
    out = out.sort_values("request_id", kind="mergesort").reset_index(drop=True)

    knn = out["knn_score"].to_numpy(dtype=np.float32)
    mknn = out["multi_knn_score"].to_numpy(dtype=np.float32)
    rp3 = out["rp3_score"].to_numpy(dtype=np.float32)
    mrp3 = out["multi_rp3_score"].to_numpy(dtype=np.float32)
    sknn = out["strong_knn_score"].to_numpy(dtype=np.float32)
    smknn = out["strong_multi_knn_score"].to_numpy(dtype=np.float32)

    out["knn_combined"] = (knn + np.float32(MULTI_KNN_WEIGHT) * mknn).astype(np.float32)
    rp3_comb = (rp3 + np.float32(MULTI_RP3_WEIGHT) * mrp3).astype(np.float32)
    out["rp3_combined"] = rp3_comb
    strong_comb = (sknn + np.float32(MULTI_STRONG_WEIGHT) * smknn).astype(np.float32)
    out["strong_combined"] = strong_comb

    v6 = out["v_6h"].to_numpy(dtype=np.float32)
    m6 = out["m_6h"].to_numpy(dtype=np.float32)
    v24 = out["v_24h"].to_numpy(dtype=np.float32)
    f24 = out["f_24h"].to_numpy(dtype=np.float32)
    m24 = out["m_24h"].to_numpy(dtype=np.float32)
    v3d = out["v_3d"].to_numpy(dtype=np.float32)
    m3d = out["m_3d"].to_numpy(dtype=np.float32)
    v28 = out["v_28d"].to_numpy(dtype=np.float32)
    f28 = out["f_28d"].to_numpy(dtype=np.float32)
    m28 = out["m_28d"].to_numpy(dtype=np.float32)

    out["msg_per_view_6h"] = (m6 / (v6 + np.float32(1.0))).astype(np.float32)
    out["msg_per_view_24h"] = (m24 / (v24 + np.float32(1.0))).astype(np.float32)
    out["msg_per_view_3d"] = (m3d / (v3d + np.float32(1.0))).astype(np.float32)
    out["msg_per_view_28d"] = (m28 / (v28 + np.float32(1.0))).astype(np.float32)
    out["fav_per_view_24h"] = (f24 / (v24 + np.float32(1.0))).astype(np.float32)
    out["fav_per_view_28d"] = (f28 / (v28 + np.float32(1.0))).astype(np.float32)

    out["v_6h_vs_24h"] = (v6 / (v24 + np.float32(1.0))).astype(np.float32)
    out["v_24h_vs_3d"] = (v24 / (v3d + np.float32(1.0))).astype(np.float32)
    out["v_3d_vs_28d"] = (v3d / (v28 + np.float32(1.0))).astype(np.float32)

    anc_v28 = out["anc_v_28d"].to_numpy(dtype=np.float32)
    anc_m28 = out["anc_m_28d"].to_numpy(dtype=np.float32)
    anc_spop = out["anc_smart_pop"].to_numpy(dtype=np.float32)
    spop = out["smart_pop"].to_numpy(dtype=np.float32)

    out["anc_msg_per_view_28d"] = (anc_m28 / (anc_v28 + np.float32(1.0))).astype(np.float32)
    out["pop_ratio_to_anc"] = (spop / (anc_spop + np.float32(1.0))).astype(np.float32)
    out["v28_ratio_to_anc"] = (v28 / (anc_v28 + np.float32(1.0))).astype(np.float32)
    out["m28_ratio_to_anc"] = (m28 / (anc_m28 + np.float32(1.0))).astype(np.float32)
    out["age_diff_to_anc_h"] = (
        out["item_last_age_h"].to_numpy(dtype=np.float32)
        - out["anc_last_age_h"].to_numpy(dtype=np.float32)
    ).astype(np.float32)

    g = out.groupby("request_id", sort=False)
    out["req_uhist_cnt"] = g["is_user_hist"].transform("sum").astype(np.float32)

    out["u_item_age_rank"] = g["u_item_last_age_h"].rank(ascending=True, method="first", na_option="bottom").astype(np.float32)
    out["u_item_views_rank"] = g["u_item_views"].rank(ascending=False, method="first", na_option="bottom").astype(np.float32)
    out["knn_rank"] = g["knn_score"].rank(ascending=False, method="first", na_option="bottom").astype(np.float32)
    out["rp3_comb_rank"] = g["rp3_combined"].rank(ascending=False, method="first", na_option="bottom").astype(np.float32)
    out["multi_rp3_rank"] = g["multi_rp3_score"].rank(ascending=False, method="first", na_option="bottom").astype(np.float32)
    out["strong_comb_rank"] = g["strong_combined"].rank(ascending=False, method="first", na_option="bottom").astype(np.float32)
    out["pop_rank"] = g["smart_pop"].rank(ascending=False, method="first", na_option="bottom").astype(np.float32)
    out["fresh_rank"] = g["item_last_age_h"].rank(ascending=True, method="first", na_option="bottom").astype(np.float32)
    out["cr28_rank"] = g["msg_per_view_28d"].rank(ascending=False, method="first", na_option="bottom").astype(np.float32)

    same_mask = out["same_location"].to_numpy(dtype=np.int8) == 1
    pop_rank_loc = np.full(len(out), np.nan, dtype=np.float32)
    if same_mask.any():
        pop_rank_loc[same_mask] = (
            out.loc[same_mask]
            .groupby("request_id", sort=False)["smart_pop"]
            .rank(ascending=False, method="first", na_option="bottom")
            .to_numpy(dtype=np.float32)
        )
    out["pop_rank_same_loc"] = pop_rank_loc

    max_knn = g["knn_score"].transform("max").to_numpy(dtype=np.float32)
    max_rp3c = g["rp3_combined"].transform("max").to_numpy(dtype=np.float32)
    max_mrp3 = g["multi_rp3_score"].transform("max").to_numpy(dtype=np.float32)
    max_pop = g["smart_pop"].transform("max").to_numpy(dtype=np.float32)

    out["knn_rel"] = np.divide(knn, max_knn, out=np.zeros_like(knn), where=max_knn > 0).astype(np.float32)
    out["rp3_comb_rel"] = np.divide(rp3_comb, max_rp3c, out=np.zeros_like(rp3_comb), where=max_rp3c > 0).astype(np.float32)
    out["multi_rp3_rel"] = np.divide(mrp3, max_mrp3, out=np.zeros_like(mrp3), where=max_mrp3 > 0).astype(np.float32)
    out["pop_rel"] = np.divide(spop, max_pop, out=np.zeros_like(spop), where=max_pop > 0).astype(np.float32)

    # Z-нормировка rp3_combined внутри request_id (ddof=0 — идентично _zscore_1d)
    mean_rp3c = g["rp3_combined"].transform("mean").to_numpy(dtype=np.float32)
    std_rp3c = g["rp3_combined"].transform("std", ddof=0).fillna(0.0).to_numpy(dtype=np.float32)
    out["rp3_comb_z"] = np.divide(
        rp3_comb - mean_rp3c, std_rp3c, out=np.zeros_like(rp3_comb), where=std_rp3c > np.float32(1e-6)
    ).astype(np.float32)
    return out


def build_single_request_matrix(cand_cols, meta_dict):
    """Pure-NumPy сборка матрицы признаков (n_cands, n_features) для одного онлайн-запроса."""
    knn = np.asarray(cand_cols["knn_score"], dtype=np.float32)
    n = len(knn)
    X = np.empty((n, len(FEATURE_COLS)), dtype=np.float32)
    if n == 0:
        return X

    mknn = np.asarray(cand_cols["multi_knn_score"], dtype=np.float32)
    rp3 = np.asarray(cand_cols["rp3_score"], dtype=np.float32)
    mrp3 = np.asarray(cand_cols["multi_rp3_score"], dtype=np.float32)
    sknn = np.asarray(cand_cols["strong_knn_score"], dtype=np.float32)
    smknn = np.asarray(cand_cols["strong_multi_knn_score"], dtype=np.float32)
    is_uh = np.asarray(cand_cols["is_user_hist"], dtype=np.float32)
    same_loc = np.asarray(cand_cols["same_location"], dtype=np.int8)

    u_views = np.asarray(cand_cols["u_item_views"], dtype=np.float32)
    u_last_age = np.asarray(cand_cols["u_item_last_age_h"], dtype=np.float32)

    knn_comb = (knn + np.float32(MULTI_KNN_WEIGHT) * mknn).astype(np.float32)
    rp3_comb = (rp3 + np.float32(MULTI_RP3_WEIGHT) * mrp3).astype(np.float32)
    strong_comb = (sknn + np.float32(MULTI_STRONG_WEIGHT) * smknn).astype(np.float32)

    v6 = np.asarray(cand_cols["v_6h"], dtype=np.float32)
    m6 = np.asarray(cand_cols["m_6h"], dtype=np.float32)
    v24 = np.asarray(cand_cols["v_24h"], dtype=np.float32)
    f24 = np.asarray(cand_cols["f_24h"], dtype=np.float32)
    m24 = np.asarray(cand_cols["m_24h"], dtype=np.float32)
    v3d = np.asarray(cand_cols["v_3d"], dtype=np.float32)
    m3d = np.asarray(cand_cols["m_3d"], dtype=np.float32)
    v28 = np.asarray(cand_cols["v_28d"], dtype=np.float32)
    f28 = np.asarray(cand_cols["f_28d"], dtype=np.float32)
    m28 = np.asarray(cand_cols["m_28d"], dtype=np.float32)
    item_age = np.asarray(cand_cols["item_last_age_h"], dtype=np.float32)
    spop = np.asarray(cand_cols["smart_pop"], dtype=np.float32)

    cr6 = (m6 / (v6 + np.float32(1.0))).astype(np.float32)
    cr24 = (m24 / (v24 + np.float32(1.0))).astype(np.float32)
    cr3d = (m3d / (v3d + np.float32(1.0))).astype(np.float32)
    cr28 = (m28 / (v28 + np.float32(1.0))).astype(np.float32)
    fr24 = (f24 / (v24 + np.float32(1.0))).astype(np.float32)
    fr28 = (f28 / (v28 + np.float32(1.0))).astype(np.float32)

    v6_24 = (v6 / (v24 + np.float32(1.0))).astype(np.float32)
    v24_3d = (v24 / (v3d + np.float32(1.0))).astype(np.float32)
    v3d_28 = (v3d / (v28 + np.float32(1.0))).astype(np.float32)

    anc_v28 = np.float32(meta_dict.get("anc_v_28d", np.nan))
    anc_m28 = np.float32(meta_dict.get("anc_m_28d", np.nan))
    anc_spop = np.float32(meta_dict.get("anc_smart_pop", np.nan))
    anc_age = np.float32(meta_dict.get("anc_last_age_h", np.nan))

    anc_cr28 = np.float32(anc_m28 / (anc_v28 + np.float32(1.0)))
    pop_ratio = (spop / (anc_spop + np.float32(1.0))).astype(np.float32)
    v28_ratio = (v28 / (anc_v28 + np.float32(1.0))).astype(np.float32)
    m28_ratio = (m28 / (anc_m28 + np.float32(1.0))).astype(np.float32)
    age_diff = (item_age - anc_age).astype(np.float32)

    req_uhist_cnt = np.float32(np.sum(is_uh))
    u_age_rank = _rank_first_1d(u_last_age, ascending=True)
    u_views_rank = _rank_first_1d(u_views, ascending=False)
    knn_rank = _rank_first_1d(knn, ascending=False)
    rp3_comb_rank = _rank_first_1d(rp3_comb, ascending=False)
    multi_rp3_rank = _rank_first_1d(mrp3, ascending=False)
    strong_comb_rank = _rank_first_1d(strong_comb, ascending=False)
    pop_rank = _rank_first_1d(spop, ascending=False)
    fresh_rank = _rank_first_1d(item_age, ascending=True)
    cr28_rank = _rank_first_1d(cr28, ascending=False)

    same_mask = same_loc == 1
    pop_rank_loc = np.full(n, np.nan, dtype=np.float32)
    if same_mask.any():
        pop_rank_loc[same_mask] = _rank_first_1d(spop[same_mask], ascending=False)

    max_knn = float(np.nanmax(knn)) if not np.isnan(knn).all() else 0.0
    max_rp3c = float(np.nanmax(rp3_comb)) if not np.isnan(rp3_comb).all() else 0.0
    max_mrp3 = float(np.nanmax(mrp3)) if not np.isnan(mrp3).all() else 0.0
    max_pop = float(np.nanmax(spop)) if not np.isnan(spop).all() else 0.0

    knn_rel = (knn / np.float32(max_knn)).astype(np.float32) if max_knn > 0.0 else np.zeros(n, dtype=np.float32)
    rp3_comb_rel = (rp3_comb / np.float32(max_rp3c)).astype(np.float32) if max_rp3c > 0.0 else np.zeros(n, dtype=np.float32)
    multi_rp3_rel = (mrp3 / np.float32(max_mrp3)).astype(np.float32) if max_mrp3 > 0.0 else np.zeros(n, dtype=np.float32)
    pop_rel = (spop / np.float32(max_pop)).astype(np.float32) if max_pop > 0.0 else np.zeros(n, dtype=np.float32)
    rp3_comb_z = _zscore_1d(rp3_comb)

    c = 0
    X[:, c] = knn; c += 1
    X[:, c] = np.asarray(cand_cols["knn_shrunk"], dtype=np.float32); c += 1
    X[:, c] = rp3; c += 1
    X[:, c] = mknn; c += 1
    X[:, c] = mrp3; c += 1
    X[:, c] = np.asarray(cand_cols["multi_knn_hits"], dtype=np.float32); c += 1
    X[:, c] = sknn; c += 1
    X[:, c] = smknn; c += 1
    X[:, c] = np.asarray(cand_cols["knn_item_deg"], dtype=np.float32); c += 1
    X[:, c] = np.asarray(cand_cols["knn_item_strong_deg"], dtype=np.float32); c += 1
    X[:, c] = knn_comb; c += 1
    X[:, c] = rp3_comb; c += 1
    X[:, c] = strong_comb; c += 1
    X[:, c] = np.asarray(cand_cols["is_knn"], dtype=np.float32); c += 1
    X[:, c] = np.asarray(cand_cols["is_knn_primary"], dtype=np.float32); c += 1
    X[:, c] = is_uh; c += 1
    X[:, c] = np.asarray(cand_cols["is_pop_loc"], dtype=np.float32); c += 1
    X[:, c] = np.asarray(cand_cols["is_pop_fill"], dtype=np.float32); c += 1
    X[:, c] = same_loc.astype(np.float32); c += 1

    X[:, c] = u_views; c += 1
    X[:, c] = np.asarray(cand_cols["u_item_favs"], dtype=np.float32); c += 1
    X[:, c] = np.asarray(cand_cols["u_item_last_view_age_h"], dtype=np.float32); c += 1
    X[:, c] = np.asarray(cand_cols["u_item_last_fav_age_h"], dtype=np.float32); c += 1
    X[:, c] = u_last_age; c += 1

    for sc in STAT_COLS:
        X[:, c] = np.asarray(cand_cols[sc], dtype=np.float32)
        c += 1
    X[:, c] = item_age; c += 1
    X[:, c] = spop; c += 1

    X[:, c] = cr6; c += 1
    X[:, c] = cr24; c += 1
    X[:, c] = cr3d; c += 1
    X[:, c] = cr28; c += 1
    X[:, c] = fr24; c += 1
    X[:, c] = fr28; c += 1
    X[:, c] = v6_24; c += 1
    X[:, c] = v24_3d; c += 1
    X[:, c] = v3d_28; c += 1

    for mc in META_FEATURE_COLS:
        X[:, c] = np.float32(meta_dict.get(mc, np.nan))
        c += 1
    X[:, c] = anc_cr28; c += 1
    X[:, c] = pop_ratio; c += 1
    X[:, c] = v28_ratio; c += 1
    X[:, c] = m28_ratio; c += 1
    X[:, c] = age_diff; c += 1

    X[:, c] = req_uhist_cnt; c += 1
    X[:, c] = u_age_rank; c += 1
    X[:, c] = u_views_rank; c += 1
    X[:, c] = knn_rank; c += 1
    X[:, c] = rp3_comb_rank; c += 1
    X[:, c] = multi_rp3_rank; c += 1
    X[:, c] = strong_comb_rank; c += 1
    X[:, c] = pop_rank; c += 1
    X[:, c] = pop_rank_loc; c += 1
    X[:, c] = fresh_rank; c += 1
    X[:, c] = cr28_rank; c += 1
    X[:, c] = knn_rel; c += 1
    X[:, c] = rp3_comb_rel; c += 1
    X[:, c] = multi_rp3_rel; c += 1
    X[:, c] = pop_rel; c += 1
    X[:, c] = rp3_comb_z; c += 1
    return X


def _extract_topk_unique(item_ids, scores, top_k=10):
    """Быстрый отбор топ-K уникальных item_id по убыванию score."""
    if len(scores) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    order = np.argsort(-scores, kind="mergesort")
    out_items = []
    out_scores = []
    seen = set()
    for idx in order:
        it = int(item_ids[idx])
        if it in seen:
            continue
        seen.add(it)
        out_items.append(it)
        out_scores.append(float(scores[idx]))
        if len(out_items) >= top_k:
            break
    return np.asarray(out_items, dtype=np.int64), np.asarray(out_scores, dtype=np.float32)


class OnlineRankerService:
    """Онлайн-сервис ранжирования: держит CatBoost в памяти, скорит одиночные запросы и батчи."""

    def __init__(self, model_path=MODEL_PATH, thread_count=THREAD_COUNT):
        self.model = CatBoostRanker()
        self.model.load_model(model_path)
        self.thread_count = int(thread_count)

    def predict_matrix(self, X):
        if len(X) == 0:
            return np.empty(0, dtype=np.float32)
        return np.asarray(self.model.predict(X, thread_count=self.thread_count), dtype=np.float32)

    def rank_single(self, item_ids, cand_cols, meta_dict, top_k=TOP_K):
        """Онлайн-ранжирование одного запроса (субмиллисекундный путь)."""
        X = build_single_request_matrix(cand_cols, meta_dict)
        scores = self.predict_matrix(X)
        return _extract_topk_unique(item_ids, scores, top_k=top_k)

    def rank_batch(self, cands_df, meta_df, requests_path=None, top_k=TOP_K):
        """Батчевый скоринг снимка с сохранением всех request_id и их порядка."""
        t0 = time.perf_counter()

        if requests_path and os.path.exists(requests_path):
            rid_series = pd.read_parquet(requests_path, columns=["request_id"])["request_id"]
        else:
            rid_series = meta_df["request_id"].drop_duplicates().reset_index(drop=True)

        n_reqs_src = len(rid_series)
        if cands_df.empty:
            out_df = pd.DataFrame({"request_id": rid_series, "item_ids": [""] * n_reqs_src})
            return out_df, 0.0

        df = add_features(cands_df, meta_df)
        X = df[FEATURE_COLS].to_numpy(dtype=np.float32, copy=False)
        scores = self.predict_matrix(X)
        df["score"] = scores

        rids = df["request_id"].to_numpy()
        items = df["item_id"].to_numpy(dtype=np.int64)
        n = len(rids)

        change = np.empty(n, dtype=bool)
        change[0] = True
        change[1:] = rids[1:] != rids[:-1]
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], n)

        top_map = {}
        for s, e in zip(starts, ends):
            top_items, _ = _extract_topk_unique(items[s:e], scores[s:e], top_k=top_k)
            top_map[str(rids[s])] = " ".join(str(x) for x in top_items)

        rid_strs = rid_series.astype(str).tolist()
        item_ids_out = [top_map.get(r, "") for r in rid_strs]
        out_df = pd.DataFrame({"request_id": rid_series, "item_ids": item_ids_out})
        assert len(out_df) == n_reqs_src, "Потеряны запросы при формировании ответа!"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_req_ms = elapsed_ms / max(n_reqs_src, 1)
        lens = np.array([len(s.split()) if s else 0 for s in item_ids_out], dtype=np.int32)
        print(
            f"Онлайн-скоринг (batch): {n_reqs_src:,} запросов за {elapsed_ms:.1f} мс "
            f"({per_req_ms:.3f} мс/запрос) | по {top_k}: {int((lens == top_k).sum()):,} | "
            f"1..{top_k - 1}: {int(((lens > 0) & (lens < top_k)).sum()):,} | пустых: {int((lens == 0).sum()):,}"
        )
        return out_df, df

    def benchmark_single_requests(self, cands_df, meta_df, n_samples=BENCHMARK_SINGLE_N, top_k=TOP_K):
        """Замер p50/p95/p99 латентности одиночного онлайн-запроса (после прогрева)."""
        meta_idx = meta_df.copy()
        meta_idx["request_id"] = meta_idx["request_id"].astype(str)
        meta_lookup = meta_idx.drop_duplicates("request_id", keep="last").set_index("request_id").to_dict("index")

        cands_sorted = cands_df.copy()
        cands_sorted["request_id"] = cands_sorted["request_id"].astype(str)
        cands_sorted = cands_sorted.sort_values("request_id", kind="mergesort").reset_index(drop=True)

        rids = cands_sorted["request_id"].to_numpy()
        change = np.empty(len(rids), dtype=bool)
        change[0] = True
        change[1:] = rids[1:] != rids[:-1]
        starts = np.flatnonzero(change)
        ends = np.append(starts[1:], len(rids))

        prepared = []
        raw_arrays = {col: cands_sorted[col].to_numpy() for col in RAW_CAND_COLS}
        item_arr = cands_sorted["item_id"].to_numpy(dtype=np.int64)
        for s, e in zip(starts[:n_samples], ends[:n_samples]):
            rid = str(rids[s])
            c_slice = {col: raw_arrays[col][s:e] for col in RAW_CAND_COLS}
            prepared.append((item_arr[s:e], c_slice, meta_lookup.get(rid, {})))

        if not prepared:
            return {}

        for it_s, c_s, m_s in prepared[: min(10, len(prepared))]:
            self.rank_single(it_s, c_s, m_s, top_k=top_k)

        times_ms = np.empty(len(prepared), dtype=np.float64)
        for i, (it_s, c_s, m_s) in enumerate(prepared):
            t0 = time.perf_counter()
            self.rank_single(it_s, c_s, m_s, top_k=top_k)
            times_ms[i] = (time.perf_counter() - t0) * 1000.0

        stats = {
            "n": len(prepared),
            "mean_ms": float(np.mean(times_ms)),
            "p50_ms": float(np.percentile(times_ms, 50)),
            "p95_ms": float(np.percentile(times_ms, 95)),
            "p99_ms": float(np.percentile(times_ms, 99)),
        }
        print(
            f"Латентность одиночного запроса (n={stats['n']}): "
            f"mean={stats['mean_ms']:.3f} мс | p50={stats['p50_ms']:.3f} мс | "
            f"p95={stats['p95_ms']:.3f} мс | p99={stats['p99_ms']:.3f} мс"
        )
        return stats


def main():
    svc = OnlineRankerService(MODEL_PATH, thread_count=THREAD_COUNT)

    if MODE == "val":
        print("--- Онлайн-проверка на валидационном окне ---")
        cands = pd.read_parquet(VAL_CANDIDATES_PATH)
        meta = pd.read_parquet(VAL_META_PATH)
        tgts = pd.read_parquet(VAL_TARGETS_PATH, columns=["request_id", "item_id"])

        if "cutoff_us" in cands.columns and cands["cutoff_us"].nunique() >= 2:
            val_cutoff = sorted(cands["cutoff_us"].unique())[-1]
            cands = cands[cands["cutoff_us"] == val_cutoff].reset_index(drop=True)
            val_rids = set(cands["request_id"].astype(str).unique())
            meta = meta[meta["request_id"].astype(str).isin(val_rids)].reset_index(drop=True)
            tgts = tgts[tgts["request_id"].astype(str).isin(val_rids)].reset_index(drop=True)
            print(f"Валидационное окно cutoff_us={val_cutoff}: {len(cands):,} строк ({len(val_rids):,} запросов)")

        if BENCHMARK_SINGLE_N > 0:
            svc.benchmark_single_requests(cands, meta, n_samples=BENCHMARK_SINGLE_N, top_k=TOP_K)

        _, scored_df = svc.rank_batch(cands, meta, requests_path=None, top_k=TOP_K)
        tgts["request_id"] = tgts["request_id"].astype(str)
        targets_by_req = tgts.groupby("request_id", sort=False)["item_id"].apply(set).to_dict()
        ndcg_all, hit_rate, ndcg_cond = compute_ranking_metrics(scored_df, "score", targets_by_req)
        print(f"Online Val NDCG@10 (все): {ndcg_all:.5f} | hit_pool: {hit_rate:.4f} | в пуле: {ndcg_cond:.5f}")
    else:
        print("--- Прод-скоринг суточного снимка ---")
        cands = pd.read_parquet(PROD_CANDIDATES_PATH)
        meta = pd.read_parquet(PROD_META_PATH)

        if BENCHMARK_SINGLE_N > 0:
            svc.benchmark_single_requests(cands, meta, n_samples=BENCHMARK_SINGLE_N, top_k=TOP_K)

        sub, _ = svc.rank_batch(cands, meta, requests_path=PROD_REQUESTS_PATH, top_k=TOP_K)
        sub.to_csv(OUTPUT_SUBMISSION_PATH, index=False)
        print(f"Сохранено: {OUTPUT_SUBMISSION_PATH}")

    del svc
    gc.collect()


if __name__ == "__main__":
    main()