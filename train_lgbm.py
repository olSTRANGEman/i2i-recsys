"""Стадия 2б: обучение LightGBM LambdaRank и честный подбор веса ансамбля CatBoost + LightGBM.

Переиспользует load_cutoffs_matrix() из train_catboost.py, обучает детерминированный LightGBM
с временными весами окон и подбирает вес z-score бленда строго на валидационной модели
CatBoost (catboost_val.cbm) до финального дообучения на всех окнах.
"""

import gc
import json
import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRanker

from online_pipeline import (
    ENSEMBLE_CONFIG_PATH,
    FEATURE_COLS,
    LGBM_MODEL_PATH,
    MODEL_PATH,
    _zscore_1d,
    add_features,
    group_boundaries,
    score_ndcg_at_10,
)
from train_catboost import (
    FEATURE_REQ_CHUNK,
    SEED,
    TIME_WINDOW_DECAY,
    VAL_MODEL_PATH,
    iter_request_chunks,
    load_cutoffs_matrix,
    prepare_window_df,
)

# ==================== НАСТРОЙКИ LIGHTGBM ====================
RETRAIN_FULL_FOR_PROD = True
TUNE_ENSEMBLE_WEIGHT = False  # False — не перезаписывать ensemble_config.json, оставить константный вес
FIXED_CB_WEIGHT = 0.30
LGB_NUM_BOOST_ROUND = 2500
LGB_EARLY_STOPPING = 120
LGB_NUM_THREADS = 8
LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "lambdarank_truncation_level": 20,
    "learning_rate": 0.04,
    "num_leaves": 63,
    "min_child_samples": 80,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 1.0,
    "reg_lambda": 8.0,
    "max_bin": 127,
    "n_jobs": LGB_NUM_THREADS,
    "random_state": SEED,
    "seed": SEED,
    "bagging_seed": SEED,
    "feature_fraction_seed": SEED,
    "data_random_seed": SEED,
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}
# ============================================================


def _build_lgb_dataset(cands_path, reqs_meta, cutoffs, subsample_neg=False, time_decay=None, ref_ds=None, label="train"):
    """Собирает LightGBM Dataset через общий загрузчик load_cutoffs_matrix() (с free_raw_data=True).

    Ожидает:
        cands_path, reqs_meta, cutoffs, subsample_neg, time_decay: параметры выборки;
        ref_ds (lgb.Dataset | None): обучающий датасет-эталон бинов для val_ds.
    Возвращает:
        tuple(dataset, n_rows, n_groups, total_pos).
    """
    X, y, _, g_sizes, w, total_pos = load_cutoffs_matrix(
        cands_path, reqs_meta, cutoffs, pos_only=True, subsample_neg=subsample_neg, time_decay=time_decay, label=label
    )
    if X is None:
        return None, 0, 0, 0
    n_rows = len(X)
    # В LightGBM max_bin задаётся до construct(), а веса передаются построчно (длины X)
    ds = lgb.Dataset(
        X, label=y, group=g_sizes, weight=w, feature_name=FEATURE_COLS,
        params={"max_bin": LGB_PARAMS["max_bin"]}, reference=ref_ds, free_raw_data=True,
    )
    ds.construct()
    del X, y, w
    gc.collect()
    return ds, n_rows, len(g_sizes), total_pos


def _eval_ensemble_streaming(lgb_model, cb_model, cands_path, reqs_meta, cutoff_val, targets_path):
    """Стримингово сравнивает LightGBM, CatBoost и сетку весов z-score бленда на полном валидационном окне.

    Ожидает:
        lgb_model: обученный lgb.Booster;
        cb_model: валидационный CatBoostRanker (catboost_val.cbm) или None;
        cands_path, reqs_meta, cutoff_val, targets_path: данные валидационного окна.
    Возвращает:
        dict: {cb_weight: (ndcg_all, hit_pool_rate, ndcg_in_pool)}.
    """
    df = prepare_window_df(cands_path, cutoff_val, pos_only=False)
    if df is None:
        return {}

    val_rids_set = set(df["request_id"].astype(str).unique())
    tgts = pd.read_parquet(targets_path, columns=["request_id", "item_id"])
    tgts["request_id"] = tgts["request_id"].astype(str)
    targets_by_req = tgts[tgts["request_id"].isin(val_rids_set)].groupby("request_id", sort=False)["item_id"].apply(set).to_dict()
    del tgts

    weights = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0] if cb_model is not None else [0.0]
    ndcg_sums = {w: 0.0 for w in weights}
    ndcg_hit_sums = {w: 0.0 for w in weights}
    n_eval = n_with_pos = 0
    discounts = 1.0 / np.log2(np.arange(2, 12))

    for chunk_df in iter_request_chunks(df, FEATURE_REQ_CHUNK):
        rids_needed = set(chunk_df["request_id"].astype(str).unique())
        feat_df = add_features(chunk_df, reqs_meta[reqs_meta["request_id"].isin(rids_needed)])
        X_c = feat_df[FEATURE_COLS].to_numpy(dtype=np.float32, copy=False)

        lgb_sc = np.asarray(lgb_model.predict(X_c, num_threads=LGB_NUM_THREADS), dtype=np.float32)
        cb_sc = np.asarray(cb_model.predict(X_c, thread_count=LGB_NUM_THREADS), dtype=np.float32) if cb_model is not None else None
        rids = feat_df["request_id"].to_numpy()
        items = feat_df["item_id"].to_numpy(dtype=np.int64)

        for s, e in zip(*group_boundaries(rids)):
            rel = targets_by_req.get(str(rids[s]))
            if not rel:
                continue
            g_items = items[s:e]
            z_lgb = _zscore_1d(lgb_sc[s:e])
            z_cb = _zscore_1d(cb_sc[s:e]) if cb_sc is not None else None
            has_pos = False
            for w in weights:
                sc = z_lgb if (w == 0.0 or z_cb is None) else (z_cb if w == 1.0 else (w * z_cb + (1.0 - w) * z_lgb))
                ndcg, has_pos = score_ndcg_at_10(g_items, sc, rel, discounts)
                ndcg_sums[w] += ndcg
                if has_pos:
                    ndcg_hit_sums[w] += ndcg
            n_eval += 1
            if has_pos:
                n_with_pos += 1
        del feat_df, X_c, lgb_sc, cb_sc

    del df, targets_by_req
    gc.collect()
    hit_rate = n_with_pos / n_eval if n_eval else 0.0
    return {w: (ndcg_sums[w] / max(n_eval, 1), hit_rate, ndcg_hit_sums[w] / max(n_with_pos, 1)) for w in weights}


def run_train_lgbm():
    """Обучает LightGBM LambdaRank, честно подбирает cb_weight по catboost_val.cbm (пишет ensemble_config.json)
    и при RETRAIN_FULL_FOR_PROD=True дообучает финальный lgbm_ranker.txt на всех окнах."""
    np.random.seed(SEED)
    print(f"\n--- 2b. Обучение LightGBM LambdaRank ({len(FEATURE_COLS)} фичей) ---", flush=True)
    reqs_meta = pd.read_parquet("train_requests.parquet")
    reqs_meta["request_id"] = reqs_meta["request_id"].astype(str)

    cutoffs = sorted(int(c) for c in pd.read_parquet("train_candidates.parquet", columns=["cutoff_us"])["cutoff_us"].unique())
    val_cutoff, train_cutoffs = cutoffs[-1], cutoffs[:-1]

    train_ds, n_tr, n_gr, n_pos = _build_lgb_dataset(
        "train_candidates.parquet", reqs_meta, train_cutoffs,
        subsample_neg=True, time_decay=TIME_WINDOW_DECAY, label="train",
    )
    print(f"LGBM Train: {n_tr:,} строк ({n_gr:,} запросов), позитивов: {n_pos:,}", flush=True)

    val_ds, n_vp, _, n_vp_pos = _build_lgb_dataset(
        "train_candidates.parquet", reqs_meta, [val_cutoff],
        subsample_neg=False, time_decay=None, ref_ds=train_ds, label="val_pos",
    )
    print(f"LGBM Val (eval_set): {n_vp:,} строк, позитивов: {n_vp_pos:,}", flush=True)

    t0 = time.time()
    model = lgb.train(
        LGB_PARAMS, train_ds, num_boost_round=LGB_NUM_BOOST_ROUND,
        valid_sets=[val_ds], valid_names=["val"],
        callbacks=[lgb.early_stopping(LGB_EARLY_STOPPING), lgb.log_evaluation(100)],
    )
    dt = time.time() - t0
    best_it = max(int(model.best_iteration), 50)
    del train_ds, val_ds
    gc.collect()

    if not RETRAIN_FULL_FOR_PROD:
        model.save_model(LGBM_MODEL_PATH)
        print(f"LightGBM модель сохранена в {LGBM_MODEL_PATH} (best_iter={best_it}, {dt:.1f}с)", flush=True)

    cb_model = None
    val_cb_path = VAL_MODEL_PATH if os.path.exists(VAL_MODEL_PATH) else MODEL_PATH
    if os.path.exists(val_cb_path):
        cb_model = CatBoostRanker()
        cb_model.load_model(val_cb_path)
        print(f"Для подбора бленда загружена модель: {val_cb_path}", flush=True)

    res = _eval_ensemble_streaming(model, cb_model, "train_candidates.parquet", reqs_meta, val_cutoff, "train_targets.parquet")
    print("\n--- Результаты ансамбля (CatBoost + LightGBM z-score blend) ---", flush=True)
    best_w, best_ndcg = 0.0, -1.0
    for w, (ndcg_all, hr, ndcg_in) in sorted(res.items()):
        tag = "LGBM only" if w == 0.0 else ("CatBoost only" if w == 1.0 else f"Blend CB={w:.1f}/LGB={1-w:.1f}")
        print(f"  {tag:20s} | Val NDCG@10 (все): {ndcg_all:.5f} | hit_pool: {hr:.4f} | в пуле: {ndcg_in:.5f}", flush=True)
        if ndcg_all > best_ndcg:
            best_ndcg, best_w = ndcg_all, w

    if TUNE_ENSEMBLE_WEIGHT:
        with open(ENSEMBLE_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"cb_weight": best_w, "val_ndcg10": round(best_ndcg, 5)}, f, indent=2)
        print(f"Лучший вес cb_weight={best_w:.2f} (NDCG@10={best_ndcg:.5f}) сохранён в {ENSEMBLE_CONFIG_PATH}", flush=True)
    else:
        print(
            f"Подбор веса отключён (TUNE_ENSEMBLE_WEIGHT=False): {ENSEMBLE_CONFIG_PATH} не изменён "
            f"(const cb_weight={FIXED_CB_WEIGHT:.2f}; лучший на val: {best_w:.2f} -> {best_ndcg:.5f})",
            flush=True,
        )

    if RETRAIN_FULL_FOR_PROD:
        print(f"\nДообучение LightGBM на всех окнах ({best_it} итераций) для прода...", flush=True)
        full_ds, _, _, _ = _build_lgb_dataset(
            "train_candidates.parquet", reqs_meta, cutoffs,
            subsample_neg=True, time_decay=TIME_WINDOW_DECAY, label="full",
        )
        full_model = lgb.train(LGB_PARAMS, full_ds, num_boost_round=best_it, callbacks=[lgb.log_evaluation(100)])
        full_model.save_model(LGBM_MODEL_PATH)
        del full_ds, full_model
        print(f"Полная LightGBM модель сохранена в {LGBM_MODEL_PATH}", flush=True)

    del model, cb_model, reqs_meta
    gc.collect()


if __name__ == "__main__":
    run_train_lgbm()
