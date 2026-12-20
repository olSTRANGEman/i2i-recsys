"""Стадия 2а: обучение CatBoostRanker (YetiRank, GPU) и стриминговая валидация.

Учит модель на скользящих временных окнах с экспоненциальными весами групп (свежим окнам
даётся больший вес против survivorship bias каталога). Фичи всегда считаются на полном пуле
запроса ДО равномерного сабсэмплинга негативов — поэтому ранги и z-score на обучении 1-в-1
совпадают с валидацией и продом.
"""

import gc
import time
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from online_pipeline import FEATURE_COLS, add_features, group_boundaries, score_ndcg_at_10

# ==================== НАСТРОЙКИ ОБУЧЕНИЯ ====================
MODEL_PATH = "catboost_ranker.cbm"
VAL_MODEL_PATH = "catboost_val.cbm"
RETRAIN_FULL_FOR_PROD = True  # True — дообучить финальную модель на всех окнах
SEED = 42

# CatBoostRanker (YetiRank, GPU — сбалансировано под 15 GiB RAM / 4 GiB VRAM)
CB_ITERATIONS = 3000
CB_LR = 0.04
CB_DEPTH = 6
CB_L2_REG = 6.0
CB_BORDER_COUNT = 128
CB_GPU_RAM_PART = 0.9
CB_METRIC_PERIOD = 50
CB_EARLY_STOPPING = 150
FEATURE_REQ_CHUNK = 2500      # размер чанка запросов для add_features / валидации (экономит RAM)
TRAIN_HARD_NEG_PER_REQ = 0    # 0 = строго равномерный сэмплинг (без перекоса user_hist vs графы)
TRAIN_RAND_NEG_PER_REQ = 65   # 65 негативов/запрос спокойно умещает 4-5 окон в 15 GiB RAM
TIME_WINDOW_DECAY = 0.75      # затухание веса старых окон (самое свежее=1.0, -1д=0.75, -2д=0.56...)
DAY_US = 24 * 3600 * 1_000_000
# ============================================================


def subsample_negatives_by_request(df, hard_neg=TRAIN_HARD_NEG_PER_REQ, rand_neg=TRAIN_RAND_NEG_PER_REQ, seed=SEED):
    """Уменьшает число негативов внутри каждого запроса, оставляя все позитивы.

    Ожидает:
        df (DataFrame): отсортированные по request_id кандидаты с колонкой target;
        hard_neg (int): сколько первых негативов оставить (0 для несмещённого сэмплинга);
        rand_neg (int): сколько случайных негативов добрать из оставшихся;
        seed (int): сид генератора случайных чисел.
    Возвращает:
        DataFrame: отфильтрованная копия df со сброшенным индексом.
    """
    if hard_neg <= 0 and rand_neg <= 0:
        return df

    y = df["target"].to_numpy(dtype=np.int8)
    starts, ends = group_boundaries(df["request_id"].to_numpy())
    keep = y == 1
    rng = np.random.default_rng(seed)

    for s, e in zip(starts, ends):
        neg_idx = s + np.flatnonzero(y[s:e] == 0)
        if len(neg_idx) <= hard_neg + rand_neg:
            keep[neg_idx] = True
            continue
        if hard_neg > 0:
            keep[neg_idx[:hard_neg]] = True
        if rand_neg > 0 and len(neg_idx) > hard_neg:
            keep[rng.choice(neg_idx[hard_neg:], size=rand_neg, replace=False)] = True

    return df.loc[keep].reset_index(drop=True)


def iter_request_chunks(df, req_chunk=FEATURE_REQ_CHUNK):
    """Генератор срезов DataFrame полными батчами по request_id (не разрывает группы).

    Ожидает:
        df (DataFrame): отсортированный по request_id DataFrame;
        req_chunk (int): максимальное число запросов в одном батче.
    Отдаёт (yield):
        DataFrame: очередной срез с целыми группами request_id.
    """
    starts, _ = group_boundaries(df["request_id"].to_numpy())
    n_reqs, n = len(starts), len(df)
    for rs in range(0, n_reqs, req_chunk):
        re = min(rs + req_chunk, n_reqs)
        yield df.iloc[int(starts[rs]) : int(starts[re]) if re < n_reqs else n]


def prepare_window_df(cands_path, cutoff_val, pos_only=True):
    """Загружает одно окно cutoff_us, сортирует по request_id и при необходимости оставляет только запросы с позитивом.

    Ожидает:
        cands_path (str): путь к train_candidates.parquet;
        cutoff_val (int): значение фильтра cutoff_us;
        pos_only (bool): исключать ли запросы без target=1 в пуле.
    Возвращает:
        DataFrame | None: подготовленное окно или None, если оно пустое.
    """
    df = pd.read_parquet(cands_path, filters=[("cutoff_us", "==", cutoff_val)])
    if df.empty:
        return None
    df = df.sort_values("request_id", kind="mergesort").reset_index(drop=True)
    if pos_only:
        has_pos = df.groupby("request_id", sort=False)["target"].transform("sum").to_numpy() > 0
        df = df.loc[has_pos].reset_index(drop=True)
    return df if not df.empty else None


def load_cutoffs_matrix(cands_path, reqs_meta, cutoffs, pos_only=True, subsample_neg=False, time_decay=None, label="train"):
    """Собирает единый преаллоцированный массив признаков без двойного копирования от np.concatenate.

    Ожидает:
        cands_path (str): путь к train_candidates.parquet;
        reqs_meta (DataFrame): таблица метаданных запросов train_requests.parquet;
        cutoffs (list[int]): список окон cutoff_us для объединения;
        pos_only (bool): брать только запросы с >=1 позитивом;
        subsample_neg (bool): применять ли сабсэмплинг негативов ПОСЛЕ расчёта признаков на полном пуле;
        time_decay (float | None): коэффициент суточного затухания весов (свежее окно = 1.0);
        label (str): подпись для логов.
    Возвращает:
        tuple(X, y, g_ids, group_sizes, w, total_pos): матрицы float32/int32, размеры групп,
        построчные веса (или None) и общее число позитивов.
    """
    do_sub = subsample_neg and (TRAIN_HARD_NEG_PER_REQ > 0 or TRAIN_RAND_NEG_PER_REQ > 0)
    max_cutoff = max(cutoffs) if cutoffs else 0
    win_counts, total_rows = [], 0

    for c_val in cutoffs:
        meta_c = pd.read_parquet(cands_path, columns=["request_id", "target"], filters=[("cutoff_us", "==", c_val)])
        if meta_c.empty:
            continue
        meta_c = meta_c.sort_values("request_id", kind="mergesort").reset_index(drop=True)
        if pos_only:
            has_pos = meta_c.groupby("request_id", sort=False)["target"].transform("sum").to_numpy() > 0
            meta_c = meta_c.loc[has_pos].reset_index(drop=True)
        if do_sub:
            meta_c = subsample_negatives_by_request(meta_c)
        n_rows = len(meta_c)
        win_counts.append((c_val, n_rows, int(meta_c["target"].sum()) if n_rows else 0))
        total_rows += n_rows
        del meta_c
    gc.collect()

    if total_rows == 0:
        return None, None, None, [], None, 0

    X_all = np.empty((total_rows, len(FEATURE_COLS)), dtype=np.float32)
    y_all = np.empty(total_rows, dtype=np.float32)
    g_all = np.empty(total_rows, dtype=np.int32)
    w_all = np.empty(total_rows, dtype=np.float32) if time_decay is not None else None
    group_sizes = []

    row_off = gid_offset = total_pos = 0
    for c_val, n_rows_est, n_pos_est in win_counts:
        if n_rows_est == 0:
            continue
        df = prepare_window_df(cands_path, c_val, pos_only=pos_only)
        if df is None:
            continue
        days_ago = max(0.0, (max_cutoff - c_val) / DAY_US)
        win_w = np.float32(time_decay ** days_ago) if time_decay is not None else np.float32(1.0)

        for chunk_df in iter_request_chunks(df, FEATURE_REQ_CHUNK):
            rids_needed = set(chunk_df["request_id"].astype(str).unique())
            meta_sub = reqs_meta[reqs_meta["request_id"].isin(rids_needed)]
            # Считаем признаки на ПОЛНОМ пуле запроса до сабсэмплинга негативов
            feat_df = add_features(chunk_df, meta_sub)
            if do_sub:
                feat_df = subsample_negatives_by_request(feat_df)
            m = len(feat_df)
            if m == 0:
                del feat_df, meta_sub
                continue

            X_all[row_off : row_off + m] = feat_df[FEATURE_COLS].to_numpy(dtype=np.float32, copy=False)
            y_all[row_off : row_off + m] = feat_df["target"].to_numpy(dtype=np.float32, copy=False)

            rids_c = feat_df["request_id"].to_numpy()
            starts_c, ends_c = group_boundaries(rids_c)
            sizes_c = ends_c - starts_c
            group_sizes.extend(sizes_c.tolist())

            g_c = np.repeat(np.arange(gid_offset, gid_offset + len(sizes_c), dtype=np.int32), sizes_c)
            gid_offset += len(sizes_c)
            g_all[row_off : row_off + m] = g_c
            if w_all is not None:
                w_all[row_off : row_off + m] = win_w
            row_off += m
            del feat_df, meta_sub, g_c

        total_pos += n_pos_est
        w_str = f", weight={float(win_w):.3f}" if time_decay is not None else ""
        print(f"  {label} окно {c_val}: {n_rows_est:,} строк, позитивов: {n_pos_est:,}{w_str}", flush=True)
        del df
        gc.collect()

    w_out = w_all[:row_off] if w_all is not None else None
    return X_all[:row_off], y_all[:row_off], g_all[:row_off], group_sizes, w_out, total_pos


def _build_cb_pool(cands_path, reqs_meta, cutoffs, subsample_neg=False, time_decay=None, label="train"):
    """Оборачивает результат load_cutoffs_matrix() в CatBoost Pool и сразу освобождает исходные numpy-буферы.

    Возвращает:
        tuple(pool, n_rows, n_groups, total_pos).
    """
    X, y, g_ids, g_sizes, w, total_pos = load_cutoffs_matrix(
        cands_path, reqs_meta, cutoffs, pos_only=True, subsample_neg=subsample_neg, time_decay=time_decay, label=label
    )
    if X is None:
        return None, 0, 0, 0
    n_rows = len(X)
    pool = Pool(data=X, label=y, group_id=g_ids, group_weight=w, feature_names=FEATURE_COLS)
    del X, y, g_ids, w
    gc.collect()
    return pool, n_rows, len(g_sizes), total_pos


def _eval_window_streaming(model, cands_path, reqs_meta, cutoff_val, targets_path):
    """Стримингово оценивает модель на полном валидационном окне чанками по request_id (без пика RAM).

    Ожидает:
        model: обученный CatBoostRanker с методом predict(X);
        cands_path, reqs_meta, cutoff_val, targets_path: пути и отсечка валидационного окна.
    Возвращает:
        tuple(ndcg_all, hit_pool_rate, ndcg_in_pool).
    """
    df = prepare_window_df(cands_path, cutoff_val, pos_only=False)
    if df is None:
        return 0.0, 0.0, 0.0

    val_rids_set = set(df["request_id"].astype(str).unique())
    tgts = pd.read_parquet(targets_path, columns=["request_id", "item_id"])
    tgts["request_id"] = tgts["request_id"].astype(str)
    targets_by_req = tgts[tgts["request_id"].isin(val_rids_set)].groupby("request_id", sort=False)["item_id"].apply(set).to_dict()
    del tgts

    discounts = 1.0 / np.log2(np.arange(2, 12))
    ndcg_sum = ndcg_hit_sum = 0.0
    n_eval = n_with_pos = 0

    for chunk_df in iter_request_chunks(df, FEATURE_REQ_CHUNK):
        rids_needed = set(chunk_df["request_id"].astype(str).unique())
        feat_df = add_features(chunk_df, reqs_meta[reqs_meta["request_id"].isin(rids_needed)])
        X_c = feat_df[FEATURE_COLS].to_numpy(dtype=np.float32, copy=False)
        scores = np.asarray(model.predict(X_c), dtype=np.float32)
        rids = feat_df["request_id"].to_numpy()
        items = feat_df["item_id"].to_numpy(dtype=np.int64)

        for s, e in zip(*group_boundaries(rids)):
            rel = targets_by_req.get(str(rids[s]))
            if not rel:
                continue
            ndcg, has_pos = score_ndcg_at_10(items[s:e], scores[s:e], rel, discounts)
            ndcg_sum += ndcg
            n_eval += 1
            if has_pos:
                ndcg_hit_sum += ndcg
                n_with_pos += 1
        del feat_df, X_c, scores

    del df, targets_by_req
    gc.collect()
    return (
        ndcg_sum / n_eval if n_eval else 0.0,
        n_with_pos / n_eval if n_eval else 0.0,
        ndcg_hit_sum / n_with_pos if n_with_pos else 0.0,
    )


def run_train_catboost():
    """Обучает CatBoostRanker (YetiRank, GPU), сохраняет catboost_val.cbm и feature_importance.csv,
    валидирует на shift=1 и при RETRAIN_FULL_FOR_PROD=True дообучает финальный catboost_ranker.cbm на всех окнах."""
    np.random.seed(SEED)
    print(f"\n--- 2. Обучение CatBoostRanker (YetiRank, GPU, {len(FEATURE_COLS)} фичей) ---", flush=True)
    reqs_meta = pd.read_parquet("train_requests.parquet")
    reqs_meta["request_id"] = reqs_meta["request_id"].astype(str)

    cutoffs = sorted(int(c) for c in pd.read_parquet("train_candidates.parquet", columns=["cutoff_us"])["cutoff_us"].unique())
    if len(cutoffs) < 2:
        raise ValueError("Для временного сплита нужно минимум 2 окна cutoff_us в train_candidates.parquet")

    val_cutoff, train_cutoffs = cutoffs[-1], cutoffs[:-1]
    print(f"Сплит по времени: train ({len(train_cutoffs)} окон), val (cutoff_us={val_cutoff})")

    train_pool, n_tr_rows, n_tr_reqs, n_tr_pos = _build_cb_pool(
        "train_candidates.parquet", reqs_meta, train_cutoffs,
        subsample_neg=True, time_decay=TIME_WINDOW_DECAY, label="train",
    )
    print(f"Train с позитивом: {n_tr_rows:,} строк ({n_tr_reqs:,} запросов), позитивов: {n_tr_pos:,}", flush=True)

    # Полный val_pos_pool (без сабсэмплинга) для честного early stopping
    val_pos_pool, n_vp_rows, _, n_vp_pos = _build_cb_pool(
        "train_candidates.parquet", reqs_meta, [val_cutoff],
        subsample_neg=False, time_decay=None, label="val_pos",
    )
    print(f"Val с позитивом (eval_set): {n_vp_rows:,} строк, позитивов: {n_vp_pos:,}", flush=True)

    t0 = time.time()
    cb_kwargs = dict(
        loss_function="YetiRank", task_type="GPU", gpu_ram_part=CB_GPU_RAM_PART,
        border_count=CB_BORDER_COUNT, learning_rate=CB_LR, depth=CB_DEPTH,
        l2_leaf_reg=CB_L2_REG, random_seed=SEED, verbose=100,
    )
    cb = CatBoostRanker(eval_metric="NDCG:top=10", metric_period=CB_METRIC_PERIOD, iterations=CB_ITERATIONS, **cb_kwargs)
    cb.fit(train_pool, eval_set=val_pos_pool, early_stopping_rounds=CB_EARLY_STOPPING, verbose=100)
    dt = time.time() - t0
    best_it = max(int(cb.get_best_iteration()) + 1, 50)

    imps = cb.get_feature_importance(train_pool)
    imp_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": imps}).sort_values("importance", ascending=False).reset_index(drop=True)
    imp_sum = float(imp_df["importance"].sum())
    imp_df["rank"] = np.arange(1, len(imp_df) + 1)
    imp_df["pct_of_total"] = (imp_df["importance"] / imp_sum * 100.0) if imp_sum > 0 else 0.0
    imp_df["cum_pct"] = imp_df["pct_of_total"].cumsum()
    imp_df["is_zero"] = imp_df["importance"] <= 0.0
    imp_df[["rank", "feature", "importance", "pct_of_total", "cum_pct", "is_zero"]].to_csv("feature_importance.csv", index=False)

    del train_pool, val_pos_pool
    gc.collect()

    # Сохраняем валидационную модель отдельно, чтобы train_lgbm.py подбирал бленд без утечки
    cb.save_model(VAL_MODEL_PATH)
    if not RETRAIN_FULL_FOR_PROD:
        cb.save_model(MODEL_PATH)
        print(f"\nМодель сохранена в {MODEL_PATH}", flush=True)

    ndcg_all, hit_rate, ndcg_cond = _eval_window_streaming(
        cb, "train_candidates.parquet", reqs_meta, val_cutoff, "train_targets.parquet"
    )
    print(
        f"\nCatBoost YetiRank ({len(FEATURE_COLS)} фичей) | "
        f"Val NDCG@10 (все): {ndcg_all:.5f} | hit_pool: {hit_rate:.4f} | в пуле: {ndcg_cond:.5f} | {dt:.1f}с"
    )
    print(f"Важность {len(imp_df)} фичей сохранена в feature_importance.csv (нулевых: {int(imp_df['is_zero'].sum())})")
    print(imp_df[["rank", "feature", "importance", "pct_of_total"]].head(25).to_string(index=False))

    if RETRAIN_FULL_FOR_PROD:
        print(f"\nДообучение CatBoost на всех окнах ({best_it} итераций) для прода...", flush=True)
        full_pool, _, _, _ = _build_cb_pool(
            "train_candidates.parquet", reqs_meta, cutoffs,
            subsample_neg=True, time_decay=TIME_WINDOW_DECAY, label="full",
        )
        cb_full = CatBoostRanker(iterations=best_it, **cb_kwargs)
        cb_full.fit(full_pool, verbose=100)
        cb_full.save_model(MODEL_PATH)
        del full_pool, cb_full
        print(f"Полная модель сохранена в {MODEL_PATH}", flush=True)

    del cb, reqs_meta
    gc.collect()


if __name__ == "__main__":
    run_train_catboost()
