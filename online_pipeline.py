"""Онлайн-сервис ранжирования и общий расчёт признаков (батчевый и одиночный pure-NumPy).

Батчевый add_features() и одиночный build_single_request_matrix() переиспользуют единую
функцию _compute_elementwise_features() и общие таблицы рангов/нормировок — поэтому
признаки на обучении и в онлайне совпадают 1-в-1. Поддерживает одиночный CatBoost
и ансамбль CatBoost + LightGBM с z-score блендингом внутри запроса.
"""

import gc
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
from catboost import CatBoostRanker

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in divide")

# ==================== КОНФИГ ====================
MODE = "prod"  # "val" — проверка и бенчмарк на валидации; "prod" — финальный answer.csv
MODEL_PATH = "catboost_ranker.cbm"
LGBM_MODEL_PATH = "lgbm_ranker.txt"
ENSEMBLE_CONFIG_PATH = "ensemble_config.json"

VAL_CANDIDATES_PATH = "train_candidates.parquet"
VAL_META_PATH = "train_requests.parquet"
VAL_TARGETS_PATH = "train_targets.parquet"

PROD_CANDIDATES_PATH = "prod_candidates_snapshot.parquet"
PROD_META_PATH = "prod_requests_meta.parquet"
PROD_REQUESTS_PATH = "requests.parquet"
OUTPUT_SUBMISSION_PATH = "answer.csv"

TOP_K = 10
THREAD_COUNT = 4
BENCHMARK_SINGLE_N = 500
# ================================================

MULTI_W = np.float32(0.6)
EPS = np.float32(1e-4)
ONE = np.float32(1.0)
BAYES_ALPHA = np.float32(15.0)

STAT_COLS = (
    "v_6h", "f_6h", "m_6h",
    "v_24h", "f_24h", "m_24h",
    "v_3d", "f_3d", "m_3d",
    "v_28d", "f_28d", "m_28d",
)
ANC_STAT_COLS = tuple(f"anc_{c}" for c in STAT_COLS) + ("anc_last_age_h", "anc_smart_pop")
META_FEATURE_COLS = (
    "anchor_hour", "u_group_items", "u_group_msgs",
    "u_group_views", "u_group_favs",
    "u_anc_views", "u_anc_favs", "u_anc_last_age_h",
    "group_n_items", "group_v28", "group_m28",
) + ANC_STAT_COLS

RAW_CAND_COLS = (
    "knn_score", "knn_shrunk", "rp3_score",
    "multi_knn_score", "multi_rp3_score", "max_multi_rp3_score", "multi_knn_hits",
    "strong_knn_score", "strong_multi_knn_score",
    "ease_score", "multi_ease_score", "is_ease",
    "sess_score", "multi_sess_score", "sess_bwd_score", "is_sess",
    "conv_score", "multi_conv_score", "is_conv",
    "svd_anc_cos", "svd_user_cos", "stage1_rank",
    "knn_item_deg", "knn_item_strong_deg",
    "is_knn", "is_knn_primary", "is_user_hist", "is_pop_loc", "is_pop_fill",
    "same_location",
    "u_item_views", "u_item_favs",
    "u_item_last_view_age_h", "u_item_last_fav_age_h", "u_item_last_age_h", "u_item_first_age_h",
    "u_item_n_sessions", "u_item_views_after_fav", "u_item_step_from_end",
    *STAT_COLS,
    "item_last_age_h", "item_first_age_h", "item_last_msg_age_h", "smart_pop",
)

ALL_FEATURE_COLS = [
    # Stage 1: RP3beta / kNN / strong / multi (10 доп. якорей)
    "knn_score", "knn_shrunk", "rp3_score",
    "multi_knn_score", "multi_rp3_score", "max_multi_rp3_score", "multi_knn_hits",
    "strong_knn_score", "strong_multi_knn_score",
    "knn_item_deg", "knn_item_strong_deg",
    "knn_combined", "rp3_combined", "strong_combined",
    "strong_to_all_rp3_ratio", "rp3_primary_to_multi_ratio",
    # Stage 1: EASE^R + направленный сессионный граф + конверсионный граф (24ч) + SVD
    "ease_score", "multi_ease_score", "ease_combined", "is_ease",
    "sess_score", "multi_sess_score", "sess_bwd_score", "sess_combined", "sess_fwd_to_bwd", "is_sess",
    "conv_score", "multi_conv_score", "conv_combined", "is_conv",
    "svd_anc_cos", "svd_user_cos",
    "sess_to_rp3_ratio", "src_consensus_cnt", "stage1_rank",
    # Источники и локация
    "is_knn", "is_knn_primary", "is_user_hist", "is_pop_loc", "is_pop_fill", "same_location",
    # История user x item
    "u_item_views", "u_item_favs",
    "u_item_last_view_age_h", "u_item_last_fav_age_h", "u_item_last_age_h", "u_item_first_age_h",
    "u_item_n_sessions", "u_item_views_after_fav", "u_item_step_from_end",
    "u_item_revisit_span_h", "u_item_age_vs_anc", "u_item_views_over_item_v28",
    "u_item_view_after_fav", "u_item_views_share", "is_uhist_x_rp3",
    # Свежесть и окна кандидата
    *STAT_COLS,
    "item_last_age_h", "item_first_age_h", "item_last_msg_age_h", "item_lifetime_h",
    "item_msg_to_last_age_ratio", "smart_pop", "v_per_age_h", "m_per_age_h",
    # Конверсии и динамика
    "msg_per_view_6h", "msg_per_view_24h", "msg_per_view_3d", "msg_per_view_28d",
    "fav_per_view_6h", "fav_per_view_24h", "fav_per_view_28d", "msg_per_fav_28d",
    "v_6h_vs_24h", "v_24h_vs_3d", "v_3d_vs_28d",
    "m_6h_vs_24h", "m_24h_vs_3d", "f_6h_vs_24h", "cr_6h_vs_28d",
    "group_cr28", "bayes_cr_28d", "bayes_cr_vs_group", "cand_v28_share_in_group",
    "u_group_msg_rate", "u_group_fav_rate",
    # Контекст запроса и якоря
    *META_FEATURE_COLS,
    "anc_msg_per_view_28d", "pop_ratio_to_anc", "v28_ratio_to_anc", "m28_ratio_to_anc", "age_diff_to_anc_h",
    # Внутризапросные ранги, отрывы и нормировки
    "req_uhist_cnt",
    "u_item_age_rank", "u_item_fav_age_rank", "u_item_views_rank",
    "knn_rank", "rp3_comb_rank", "multi_rp3_rank", "max_multi_rp3_rank", "strong_comb_rank",
    "ease_comb_rank", "sess_comb_rank", "conv_comb_rank", "svd_user_rank",
    "pop_rank", "pop_rank_same_loc", "rp3_rank_same_loc", "fresh_rank", "cr28_rank",
    "rp3_gap_to_top1",
    "knn_rel", "rp3_comb_rel", "multi_rp3_rel", "ease_comb_rel", "sess_comb_rel", "conv_comb_rel", "pop_rel",
    "rp3_comb_z", "ease_comb_z", "sess_comb_z",
]

# Отброшенные нулевые/отрицательные и самые слабые фичи по feature_importance.csv (156 -> 110)
DROP_FEATURES = {
    "strong_knn_score", "f_24h", "is_knn", "same_location", "is_pop_loc", "is_pop_fill",
    "anchor_hour", "u_anc_views", "u_anc_favs",
    "anc_v_6h", "anc_f_6h", "anc_m_6h", "anc_v_24h", "anc_f_24h", "anc_m_24h",
    "anc_v_3d", "anc_f_3d", "anc_m_3d", "anc_v_28d", "anc_f_28d", "anc_m_28d",
    "anc_last_age_h", "anc_smart_pop", "anc_msg_per_view_28d",
    "knn_rank", "pop_ratio_to_anc", "v28_ratio_to_anc",
    "rp3_rank_same_loc", "knn_rel", "sess_comb_z",
    "is_ease", "rp3_primary_to_multi_ratio", "sess_comb_rel",
    "rp3_score", "sess_score", "sess_fwd_to_bwd",
    "conv_score", "svd_anc_cos", "rp3_gap_to_top1", "is_knn_primary",
    "knn_shrunk", "u_anc_last_age_h", "rp3_comb_rel", "f_6h",
    "u_item_fav_age_rank", "rp3_comb_rank",
}
FEATURE_COLS = [c for c in ALL_FEATURE_COLS if c not in DROP_FEATURES]

# Спецификации внутризапросных рангов, отношений к максимуму и z-нормировок
RANK_SPECS = (
    ("u_item_last_age_h", "u_item_age_rank", True),
    ("u_item_last_fav_age_h", "u_item_fav_age_rank", True),
    ("u_item_views", "u_item_views_rank", False),
    ("knn_score", "knn_rank", False),
    ("rp3_combined", "rp3_comb_rank", False),
    ("multi_rp3_score", "multi_rp3_rank", False),
    ("max_multi_rp3_score", "max_multi_rp3_rank", False),
    ("strong_combined", "strong_comb_rank", False),
    ("ease_combined", "ease_comb_rank", False),
    ("sess_combined", "sess_comb_rank", False),
    ("conv_combined", "conv_comb_rank", False),
    ("svd_user_cos", "svd_user_rank", False),
    ("smart_pop", "pop_rank", False),
    ("item_last_age_h", "fresh_rank", True),
    ("msg_per_view_28d", "cr28_rank", False),
)
REL_SPECS = (
    ("knn_score", "knn_rel"),
    ("rp3_combined", "rp3_comb_rel"),
    ("multi_rp3_score", "multi_rp3_rel"),
    ("ease_combined", "ease_comb_rel"),
    ("sess_combined", "sess_comb_rel"),
    ("conv_combined", "conv_comb_rel"),
    ("smart_pop", "pop_rel"),
)
ZSCORE_SPECS = (
    ("rp3_combined", "rp3_comb_z"),
    ("ease_combined", "ease_comb_z"),
    ("sess_combined", "sess_comb_z"),
)


def group_boundaries(rids):
    """Находит границы (starts, ends) подряд идущих одинаковых request_id.

    Ожидает:
        rids (np.ndarray): массив request_id, предварительно отсортированный по группам.
    Возвращает:
        tuple(starts, ends): индексы начала и конца (не включительно) каждой группы.
    """
    n = len(rids)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = rids[1:] != rids[:-1]
    starts = np.flatnonzero(change)
    return starts, np.append(starts[1:], n)


def score_ndcg_at_10(g_items, g_scores, rel, discounts):
    """Считает NDCG@10 и флаг попадания хотя бы одного таргета в пул для одного запроса.

    Ожидает:
        g_items (int64[]), g_scores (float[]): кандидаты и предсказанные скоры запроса;
        rel (set[int]): множество релевантных item_id;
        discounts (float[]): предрасчитанные 1 / log2(2..11).
    Возвращает:
        tuple(ndcg, has_pos_in_pool).
    """
    has_pos = any(int(it) in rel for it in g_items)
    if len(g_scores) > 10:
        part = np.argpartition(-g_scores, 10)[:10]
        top_ord = part[np.argsort(-g_scores[part])]
    else:
        top_ord = np.argsort(-g_scores)
    dcg = sum(discounts[i] for i, it in enumerate(g_items[top_ord]) if int(it) in rel)
    idcg = float(np.sum(discounts[: min(10, len(rel))]))
    return (dcg / idcg if idcg > 0 else 0.0), has_pos


def _rank_first_1d(arr, ascending=False):
    """Быстрый 1D ранг (method='first', na_option='bottom'), 1-в-1 с pandas Series.rank.

    Ожидает:
        arr (array-like): одномерный массив значений (допускает NaN);
        ascending (bool): порядок сортировки (NaN всегда в конце).
    Возвращает:
        np.ndarray[float32]: ранги от 1 до len(arr).
    """
    n = len(arr)
    ranks = np.empty(n, dtype=np.float32)
    if n == 0:
        return ranks
    a = np.asarray(arr, dtype=np.float64)
    is_nan = np.isnan(a)
    if is_nan.all():
        ranks[:] = np.arange(1, n + 1, dtype=np.float32)
        return ranks
    key = a.copy() if ascending else -a
    key[is_nan] = np.inf
    ranks[np.argsort(key, kind="mergesort")] = np.arange(1, n + 1, dtype=np.float32)
    return ranks


def _zscore_1d(arr):
    """Z-нормировка 1D массива в float64 (ddof=0), 1-в-1 с pandas (при std <= 1e-6 возвращает нули).

    Ожидает:
        arr (array-like): одномерный числовой массив.
    Возвращает:
        np.ndarray[float32]: нормированный массив той же длины.
    """
    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return np.empty(0, dtype=np.float32)
    sd = float(np.std(a, ddof=0))
    return ((a - float(np.mean(a))) / sd).astype(np.float32) if sd > 1e-6 else np.zeros(len(a), dtype=np.float32)


def compute_ranking_metrics(df, score_col, targets_by_req):
    """Считает честный NDCG@10 по всем запросам, hit_pool и условный NDCG@10 внутри пула.

    Ожидает:
        df (DataFrame): отсортированный по request_id пул с колонками [request_id, item_id, score_col];
        targets_by_req (dict): {request_id_str: set[int]} релевантных item_id.
    Возвращает:
        tuple(mean_ndcg_all, hit_pool_rate, cond_ndcg_in_pool).
    """
    discounts = 1.0 / np.log2(np.arange(2, 12))
    rids = df["request_id"].to_numpy()
    items = df["item_id"].to_numpy(dtype=np.int64)
    scores = df[score_col].to_numpy(dtype=np.float64)
    starts, ends = group_boundaries(rids)

    ndcg_sum = ndcg_hit_sum = 0.0
    n_eval = n_with_pos = 0
    for s, e in zip(starts, ends):
        rel = targets_by_req.get(str(rids[s]))
        if not rel:
            continue
        ndcg, has_pos = score_ndcg_at_10(items[s:e], scores[s:e], rel, discounts)
        ndcg_sum += ndcg
        n_eval += 1
        if has_pos:
            ndcg_hit_sum += ndcg
            n_with_pos += 1

    return (
        ndcg_sum / n_eval if n_eval else 0.0,
        n_with_pos / n_eval if n_eval else 0.0,
        ndcg_hit_sum / n_with_pos if n_with_pos else 0.0,
    )


def _compute_elementwise_features(f):
    """Заполняет на месте словарь f всеми построчными (не зависящими от соседей в запросе) фичами.

    Ожидает:
        f (dict[str, np.ndarray[float32]]): все сырые колонки из RAW_CAND_COLS и META_FEATURE_COLS.
    Возвращает:
        None (модифицирует словарь f на месте; переиспользуется в add_features и build_single_request_matrix).
    """
    rp3_comb = (f["rp3_score"] + MULTI_W * f["multi_rp3_score"]).astype(np.float32)
    strong_comb = (f["strong_knn_score"] + MULTI_W * f["strong_multi_knn_score"]).astype(np.float32)
    ease_comb = (f["ease_score"] + MULTI_W * f["multi_ease_score"]).astype(np.float32)
    sess_comb = (f["sess_score"] + MULTI_W * f["multi_sess_score"]).astype(np.float32)
    conv_comb = (f["conv_score"] + MULTI_W * f["multi_conv_score"]).astype(np.float32)

    f["knn_combined"] = (f["knn_score"] + MULTI_W * f["multi_knn_score"]).astype(np.float32)
    f["rp3_combined"] = rp3_comb
    f["strong_combined"] = strong_comb
    f["ease_combined"] = ease_comb
    f["sess_combined"] = sess_comb
    f["conv_combined"] = conv_comb
    f["sess_fwd_to_bwd"] = (f["sess_score"] / (f["sess_bwd_score"] + EPS)).astype(np.float32)
    f["strong_to_all_rp3_ratio"] = (strong_comb / (rp3_comb + EPS)).astype(np.float32)
    f["rp3_primary_to_multi_ratio"] = (f["rp3_score"] / (f["multi_rp3_score"] + EPS)).astype(np.float32)
    f["sess_to_rp3_ratio"] = (sess_comb / (rp3_comb + EPS)).astype(np.float32)
    f["src_consensus_cnt"] = (f["is_knn"] + f["is_ease"] + f["is_sess"] + f["is_conv"] + f["is_user_hist"]).astype(np.float32)

    # История user x item и жизненный цикл объявления
    f["u_item_view_after_fav"] = (f["u_item_last_fav_age_h"] - f["u_item_last_view_age_h"]).astype(np.float32)
    f["u_item_revisit_span_h"] = (f["u_item_first_age_h"] - f["u_item_last_age_h"]).astype(np.float32)
    f["u_item_age_vs_anc"] = (f["u_item_last_age_h"] - f["u_anc_last_age_h"]).astype(np.float32)
    f["is_uhist_x_rp3"] = (f["is_user_hist"] * rp3_comb).astype(np.float32)

    v6, f6, m6 = f["v_6h"], f["f_6h"], f["m_6h"]
    v24, f24, m24 = f["v_24h"], f["f_24h"], f["m_24h"]
    v3d, m3d = f["v_3d"], f["m_3d"]
    v28, f28, m28 = f["v_28d"], f["f_28d"], f["m_28d"]
    item_last, item_first = f["item_last_age_h"], f["item_first_age_h"]

    f["u_item_views_over_item_v28"] = (f["u_item_views"] / (v28 + ONE)).astype(np.float32)
    f["item_lifetime_h"] = (item_first - item_last).astype(np.float32)
    f["item_msg_to_last_age_ratio"] = (f["item_last_msg_age_h"] / (item_last + np.float32(0.1))).astype(np.float32)
    f["v_per_age_h"] = (v28 / (item_first + ONE)).astype(np.float32)
    f["m_per_age_h"] = (m28 / (item_first + ONE)).astype(np.float32)

    # Конверсии, динамика и байесовское сглаживание к среднему по группе
    cr6 = (m6 / (v6 + ONE)).astype(np.float32)
    cr28 = (m28 / (v28 + ONE)).astype(np.float32)
    f["msg_per_view_6h"] = cr6
    f["msg_per_view_24h"] = (m24 / (v24 + ONE)).astype(np.float32)
    f["msg_per_view_3d"] = (m3d / (v3d + ONE)).astype(np.float32)
    f["msg_per_view_28d"] = cr28
    f["fav_per_view_6h"] = (f6 / (v6 + ONE)).astype(np.float32)
    f["fav_per_view_24h"] = (f24 / (v24 + ONE)).astype(np.float32)
    f["fav_per_view_28d"] = (f28 / (v28 + ONE)).astype(np.float32)
    f["msg_per_fav_28d"] = (m28 / (f28 + ONE)).astype(np.float32)

    f["v_6h_vs_24h"] = (v6 / (v24 + ONE)).astype(np.float32)
    f["v_24h_vs_3d"] = (v24 / (v3d + ONE)).astype(np.float32)
    f["v_3d_vs_28d"] = (v3d / (v28 + ONE)).astype(np.float32)
    f["m_6h_vs_24h"] = (m6 / (m24 + ONE)).astype(np.float32)
    f["m_24h_vs_3d"] = (m24 / (m3d + ONE)).astype(np.float32)
    f["f_6h_vs_24h"] = (f6 / (f24 + ONE)).astype(np.float32)
    f["cr_6h_vs_28d"] = (cr6 / (cr28 + EPS)).astype(np.float32)

    grp_cr28 = (f["group_m28"] / (f["group_v28"] + ONE)).astype(np.float32)
    bayes_cr = ((m28 + BAYES_ALPHA * grp_cr28) / (v28 + BAYES_ALPHA)).astype(np.float32)
    f["group_cr28"] = grp_cr28
    f["bayes_cr_28d"] = bayes_cr
    f["bayes_cr_vs_group"] = (bayes_cr / (grp_cr28 + EPS)).astype(np.float32)
    f["cand_v28_share_in_group"] = (v28 / (f["group_v28"] + ONE)).astype(np.float32)
    f["u_group_msg_rate"] = (f["u_group_msgs"] / (f["u_group_views"] + ONE)).astype(np.float32)
    f["u_group_fav_rate"] = (f["u_group_favs"] / (f["u_group_views"] + ONE)).astype(np.float32)

    f["anc_msg_per_view_28d"] = (f["anc_m_28d"] / (f["anc_v_28d"] + ONE)).astype(np.float32)
    f["pop_ratio_to_anc"] = (f["smart_pop"] / (f["anc_smart_pop"] + ONE)).astype(np.float32)
    f["v28_ratio_to_anc"] = (v28 / (f["anc_v_28d"] + ONE)).astype(np.float32)
    f["m28_ratio_to_anc"] = (m28 / (f["anc_m_28d"] + ONE)).astype(np.float32)
    f["age_diff_to_anc_h"] = (item_last - f["anc_last_age_h"]).astype(np.float32)


def add_features(df, req_meta_df):
    """Батчевый расчёт всех признаков (построчные + внутризапросные ранги, доли и z-score).

    Ожидает:
        df (DataFrame): сырые кандидаты с колонками RAW_CAND_COLS и request_id;
        req_meta_df (DataFrame): метаданные запросов с колонками META_FEATURE_COLS и request_id.
    Возвращает:
        DataFrame: отсортированный по request_id DataFrame со всеми вычисленными фичами из ALL_FEATURE_COLS.
    """
    meta_clean = req_meta_df[["request_id", *META_FEATURE_COLS]].copy()
    meta_clean["request_id"] = meta_clean["request_id"].astype(str)
    meta_clean = meta_clean.drop_duplicates("request_id", keep="last")

    out = df.copy()
    out["request_id"] = out["request_id"].astype(str)
    out = out.merge(meta_clean, on="request_id", how="left")
    out = out.sort_values("request_id", kind="mergesort").reset_index(drop=True)

    f = {c: out[c].to_numpy(dtype=np.float32) for c in (*RAW_CAND_COLS, *META_FEATURE_COLS)}
    _compute_elementwise_features(f)
    for k, v in f.items():
        if k not in out.columns:
            out[k] = v

    g = out.groupby("request_id", sort=False)
    out["req_uhist_cnt"] = g["is_user_hist"].transform("sum").astype(np.float32)
    sum_u_views = g["u_item_views"].transform("sum").to_numpy(dtype=np.float32)
    out["u_item_views_share"] = (f["u_item_views"] / (sum_u_views + ONE)).astype(np.float32)

    for src, dst, asc in RANK_SPECS:
        out[dst] = g[src].rank(ascending=asc, method="first", na_option="bottom").astype(np.float32)

    same_mask = out["same_location"].to_numpy(dtype=np.int8) == 1
    pop_rank_loc = np.full(len(out), np.nan, dtype=np.float32)
    rp3_rank_loc = np.full(len(out), np.nan, dtype=np.float32)
    if same_mask.any():
        g_same = out.loc[same_mask].groupby("request_id", sort=False)
        pop_rank_loc[same_mask] = g_same["smart_pop"].rank(ascending=False, method="first", na_option="bottom").to_numpy(dtype=np.float32)
        rp3_rank_loc[same_mask] = g_same["rp3_combined"].rank(ascending=False, method="first", na_option="bottom").to_numpy(dtype=np.float32)
    out["pop_rank_same_loc"] = pop_rank_loc
    out["rp3_rank_same_loc"] = rp3_rank_loc

    max_rp3c = g["rp3_combined"].transform("max").to_numpy(dtype=np.float32)
    out["rp3_gap_to_top1"] = (max_rp3c - f["rp3_combined"]).astype(np.float32)
    for src, dst in REL_SPECS:
        vals = out[src].to_numpy(dtype=np.float32)
        vmax = g[src].transform("max").to_numpy(dtype=np.float32)
        out[dst] = np.divide(vals, vmax, out=np.zeros_like(vals), where=vmax > 0).astype(np.float32)

    for src, dst in ZSCORE_SPECS:
        v64 = out[src].to_numpy(dtype=np.float64)
        mu = g[src].transform("mean").to_numpy(dtype=np.float64)
        sd = g[src].transform("std", ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
        out[dst] = np.divide(v64 - mu, sd, out=np.zeros_like(v64), where=sd > 1e-6).astype(np.float32)

    return out


def build_single_request_matrix(cand_cols, meta_dict):
    """Pure-NumPy сборка матрицы признаков для одного онлайн-запроса (без pandas groupby).

    Ожидает:
        cand_cols (dict[str, array-like]): словарь колонок RAW_CAND_COLS длины n_cands;
        meta_dict (dict[str, float]): метаданные одного запроса из META_FEATURE_COLS.
    Возвращает:
        np.ndarray[float32]: матрица формы (n_cands, len(FEATURE_COLS)) в точном порядке FEATURE_COLS.
    """
    n = len(cand_cols["knn_score"])
    if n == 0:
        return np.empty((0, len(FEATURE_COLS)), dtype=np.float32)

    f = {c: np.asarray(cand_cols[c], dtype=np.float32) for c in RAW_CAND_COLS}
    for mc in META_FEATURE_COLS:
        f[mc] = np.full(n, np.float32(meta_dict.get(mc, np.nan)), dtype=np.float32)

    _compute_elementwise_features(f)

    f["req_uhist_cnt"] = np.full(n, np.float32(np.sum(f["is_user_hist"])), dtype=np.float32)
    f["u_item_views_share"] = (f["u_item_views"] / (np.float32(np.sum(f["u_item_views"])) + ONE)).astype(np.float32)

    for src, dst, asc in RANK_SPECS:
        f[dst] = _rank_first_1d(f[src], ascending=asc)

    same_mask = np.asarray(cand_cols["same_location"], dtype=np.int8) == 1
    pop_loc = np.full(n, np.nan, dtype=np.float32)
    rp3_loc = np.full(n, np.nan, dtype=np.float32)
    if same_mask.any():
        pop_loc[same_mask] = _rank_first_1d(f["smart_pop"][same_mask], ascending=False)
        rp3_loc[same_mask] = _rank_first_1d(f["rp3_combined"][same_mask], ascending=False)
    f["pop_rank_same_loc"] = pop_loc
    f["rp3_rank_same_loc"] = rp3_loc

    rp3c = f["rp3_combined"]
    max_rp3c = float(np.nanmax(rp3c)) if not np.isnan(rp3c).all() else 0.0
    f["rp3_gap_to_top1"] = (np.float32(max_rp3c) - rp3c).astype(np.float32)
    for src, dst in REL_SPECS:
        vals = f[src]
        vmax = float(np.nanmax(vals)) if not np.isnan(vals).all() else 0.0
        f[dst] = (vals / np.float32(vmax)).astype(np.float32) if vmax > 0.0 else np.zeros(n, dtype=np.float32)
    for src, dst in ZSCORE_SPECS:
        f[dst] = _zscore_1d(f[src])

    X = np.empty((n, len(FEATURE_COLS)), dtype=np.float32)
    for i, col in enumerate(FEATURE_COLS):
        X[:, i] = f[col]
    return X


def _extract_topk_unique(item_ids, scores, top_k=10):
    """Отбирает до top_k уникальных item_id по убыванию скора (стабильная сортировка).

    Ожидает:
        item_ids (int64[]), scores (float32[]): кандидаты и их финальные оценки;
        top_k (int): максимум рекомендаций в ответе.
    Возвращает:
        tuple(top_items[int64], top_scores[float32]).
    """
    if len(scores) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    out_items, out_scores, seen = [], [], set()
    for idx in np.argsort(-scores, kind="mergesort"):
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
    """Лёгкий онлайн-сервис ранжирования: CatBoost + опциональный LightGBM (z-score бленд на CPU, ~1.7 мс/запрос)."""

    def __init__(self, model_path=MODEL_PATH, lgbm_path=LGBM_MODEL_PATH, ensemble_cfg_path=ENSEMBLE_CONFIG_PATH, thread_count=THREAD_COUNT):
        """Загружает CatBoostRanker и (при наличии файла и lightgbm) LightGBM + cb_weight из ensemble_config.json."""
        self.thread_count = int(thread_count)
        self.cb_model = CatBoostRanker()
        self.cb_model.load_model(model_path)
        self.lgb_model = None
        self.cb_weight = 1.0

        if lgb is not None and lgbm_path and os.path.exists(lgbm_path):
            self.lgb_model = lgb.Booster(model_file=lgbm_path)
            self.cb_weight = 0.65
            if ensemble_cfg_path and os.path.exists(ensemble_cfg_path):
                try:
                    with open(ensemble_cfg_path, "r", encoding="utf-8") as f:
                        self.cb_weight = float(json.load(f).get("cb_weight", 0.65))
                except Exception:
                    pass
            print(f"Ансамбль загружен: CatBoost ({self.cb_weight:.2f}) + LightGBM ({1.0 - self.cb_weight:.2f})", flush=True)

    def _predict_chunks(self, fn, X, chunk_size=500_000):
        """Универсальный батчевый инференс функции fn по матрице X кусками по chunk_size строк."""
        n = len(X)
        if n == 0:
            return np.empty(0, dtype=np.float32)
        if n <= chunk_size:
            return np.asarray(fn(X), dtype=np.float32)
        preds = np.empty(n, dtype=np.float32)
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            preds[s:e] = np.asarray(fn(X[s:e]), dtype=np.float32)
        return preds

    def _predict_cb(self, X, chunk_size=500_000):
        return self._predict_chunks(lambda m: self.cb_model.predict(m, thread_count=self.thread_count), X, chunk_size)

    def _predict_lgb(self, X, chunk_size=500_000):
        if self.lgb_model is None:
            return np.empty(0, dtype=np.float32)
        return self._predict_chunks(lambda m: self.lgb_model.predict(m, num_threads=self.thread_count), X, chunk_size)

    def rank_single(self, item_ids, cand_cols, meta_dict, top_k=TOP_K):
        """Онлайн-ранжирование одного запроса (pure NumPy + CatBoost [+ LightGBM z-score blend]).

        Ожидает:
            item_ids (int64[]), cand_cols (dict), meta_dict (dict), top_k (int).
        Возвращает:
            tuple(top_items[int64], top_scores[float32]).
        """
        X = build_single_request_matrix(cand_cols, meta_dict)
        cb_sc = self._predict_cb(X)
        if self.lgb_model is not None and self.cb_weight < 0.999:
            lgb_sc = self._predict_lgb(X)
            scores = np.float32(self.cb_weight) * _zscore_1d(cb_sc) + np.float32(1.0 - self.cb_weight) * _zscore_1d(lgb_sc)
        else:
            scores = cb_sc
        return _extract_topk_unique(item_ids, scores, top_k=top_k)

    def rank_batch(self, cands_df, meta_df, requests_path=None, top_k=TOP_K):
        """Батчевый скоринг снимка с сохранением порядка и полноты всех request_id.

        Ожидает:
            cands_df, meta_df: DataFrame кандидатов и метаданных запросов;
            requests_path (str | None): путь к исходному requests.parquet (для точного порядка и пустых ответов);
            top_k (int): число рекомендаций на запрос.
        Возвращает:
            tuple(submission_df, scored_df): таблица [request_id, item_ids] и датафрейм с колонкой score.
        """
        t0 = time.perf_counter()
        if requests_path and os.path.exists(requests_path):
            rid_series = pd.read_parquet(requests_path, columns=["request_id"])["request_id"]
        else:
            rid_series = meta_df["request_id"].drop_duplicates().reset_index(drop=True)

        n_reqs_src = len(rid_series)
        if cands_df.empty:
            return pd.DataFrame({"request_id": rid_series, "item_ids": [""] * n_reqs_src}), cands_df

        df = add_features(cands_df, meta_df)
        X = df[FEATURE_COLS].to_numpy(dtype=np.float32, copy=False)
        cb_scores = self._predict_cb(X)
        lgb_scores = self._predict_lgb(X) if (self.lgb_model is not None and self.cb_weight < 0.999) else None

        rids = df["request_id"].to_numpy()
        items = df["item_id"].to_numpy(dtype=np.int64)
        starts, ends = group_boundaries(rids)

        if lgb_scores is not None:
            scores = np.empty(len(rids), dtype=np.float32)
            w_cb, w_lgb = np.float32(self.cb_weight), np.float32(1.0 - self.cb_weight)
            for s, e in zip(starts, ends):
                scores[s:e] = w_cb * _zscore_1d(cb_scores[s:e]) + w_lgb * _zscore_1d(lgb_scores[s:e])
        else:
            scores = cb_scores
        df["score"] = scores

        top_map = {str(rids[s]): " ".join(str(x) for x in _extract_topk_unique(items[s:e], scores[s:e], top_k)[0]) for s, e in zip(starts, ends)}
        item_ids_out = [top_map.get(r, "") for r in rid_series.astype(str).tolist()]
        out_df = pd.DataFrame({"request_id": rid_series, "item_ids": item_ids_out})
        assert len(out_df) == n_reqs_src, "Потеряны запросы при формировании ответа!"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        lens = np.array([len(s.split()) if s else 0 for s in item_ids_out], dtype=np.int32)
        print(
            f"Онлайн-скоринг (batch): {n_reqs_src:,} запросов за {elapsed_ms:.1f} мс "
            f"({elapsed_ms / max(n_reqs_src, 1):.3f} мс/запрос) | по {top_k}: {int((lens == top_k).sum()):,} | "
            f"1..{top_k - 1}: {int(((lens > 0) & (lens < top_k)).sum()):,} | пустых: {int((lens == 0).sum()):,}"
        )
        return out_df, df

    def benchmark_single_requests(self, cands_df, meta_df, n_samples=BENCHMARK_SINGLE_N, top_k=TOP_K):
        """Прогревает сервис и замеряет mean/p50/p95/p99 латентность одиночного онлайн-запроса (n_samples).

        Возвращает:
            dict: {'n', 'mean_ms', 'p50_ms', 'p95_ms', 'p99_ms'} (или пустой dict, если данных нет).
        """
        meta_idx = meta_df.copy()
        meta_idx["request_id"] = meta_idx["request_id"].astype(str)
        meta_lookup = meta_idx.drop_duplicates("request_id", keep="last").set_index("request_id").to_dict("index")

        cands_sorted = cands_df.copy()
        cands_sorted["request_id"] = cands_sorted["request_id"].astype(str)
        cands_sorted = cands_sorted.sort_values("request_id", kind="mergesort").reset_index(drop=True)

        rids = cands_sorted["request_id"].to_numpy()
        starts, ends = group_boundaries(rids)
        raw_arrays = {col: cands_sorted[col].to_numpy() for col in RAW_CAND_COLS}
        item_arr = cands_sorted["item_id"].to_numpy(dtype=np.int64)
        prepared = [
            (item_arr[s:e], {col: raw_arrays[col][s:e] for col in RAW_CAND_COLS}, meta_lookup.get(str(rids[s]), {}))
            for s, e in zip(starts[:n_samples], ends[:n_samples])
        ]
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
            f"Латентность одиночного запроса (n={stats['n']}, {len(FEATURE_COLS)} фичей): "
            f"mean={stats['mean_ms']:.3f} мс | p50={stats['p50_ms']:.3f} мс | "
            f"p95={stats['p95_ms']:.3f} мс | p99={stats['p99_ms']:.3f} мс"
        )
        return stats


def main():
    """Точка входа: при MODE='val' гоняет проверку и бенчмарк на shift=1, при MODE='prod' формирует answer.csv."""
    svc = OnlineRankerService(MODEL_PATH, thread_count=THREAD_COUNT)
    if MODE == "val":
        print("--- Онлайн-проверка ансамбля на валидационном окне ---")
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
