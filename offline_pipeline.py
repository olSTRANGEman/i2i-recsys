"""Общий оркестратор офлайн-пайплайна: Stage 1 -> CatBoost -> LightGBM -> прод-снимок.

Каждый шаг при желании запускается отдельно (stage1_candidates.py, train_catboost.py,
train_lgbm.py, build_prod_snapshot.py).
"""

import gc

from build_prod_snapshot import run_build_prod_snapshot
from stage1_candidates import (
    CATALOG_PATH,
    CONV_LOOKBACK,
    CONV_WIN_S,
    EASE_LAMBDA_MAX,
    EASE_LAMBDA_MIN,
    EASE_MAX_ITEMS,
    HISTORY_PATH,
    K_CANDIDATES,
    MAX_EXTRA_ANCHORS,
    PQ_BATCH_SIZE,
    QUOTA_CONV,
    QUOTA_EASE,
    QUOTA_RP3,
    QUOTA_SESS,
    SESSION_LOOKBACK,
    SESSION_WIN_S,
    SVD_DIM,
    TRAIN_SHIFTS,
    get_max_history_time,
    load_catalog_lookup,
    run_stage1_train,
)
from train_catboost import run_train_catboost
from train_lgbm import run_train_lgbm

RUN_STAGE1 = True             # 1. Генерация train_candidates.parquet (stage1_candidates.py)
RUN_TRAIN_CATBOOST = True     # 2. Обучение CatBoostRanker + валидация (train_catboost.py)
RUN_TRAIN_LGBM = True         # 2б. Обучение LightGBM LambdaRank + бленд (train_lgbm.py)
BUILD_PROD_SNAPSHOT = False   # 3. Сборка prod_candidates_snapshot.parquet (build_prod_snapshot.py)
# ================================================================


def main():
    """Последовательно запускает выбранные флагами этапы: Stage 1 -> CatBoost -> LightGBM -> prod snapshot."""
    cat_item_ids = cat_group_ids = cat_loc_ids = None
    max_time = None

    if RUN_STAGE1 or BUILD_PROD_SNAPSHOT:
        cat_item_ids, cat_group_ids, cat_loc_ids = load_catalog_lookup(CATALOG_PATH)
        print(f"Каталог загружен: {len(cat_item_ids):,} активных объявлений", flush=True)
        max_time = get_max_history_time(HISTORY_PATH, PQ_BATCH_SIZE)
        print(
            f"max_time={max_time} | shifts={TRAIN_SHIFTS} | k={K_CANDIDATES} | "
            f"extra_anchors={MAX_EXTRA_ANCHORS} | EASE(M<={EASE_MAX_ITEMS}, lam={EASE_LAMBDA_MIN}..{EASE_LAMBDA_MAX}) | "
            f"Session(win={SESSION_WIN_S // 3600}ч, lag={SESSION_LOOKBACK}) | "
            f"Conv(win={CONV_WIN_S // 3600}ч, lag={CONV_LOOKBACK}) | SVD(d={SVD_DIM}) | "
            f"Quotas(RP3={QUOTA_RP3}, Conv={QUOTA_CONV}, Sess={QUOTA_SESS}, EASE={QUOTA_EASE})",
            flush=True,
        )

    if RUN_STAGE1:
        run_stage1_train(cat_item_ids, cat_group_ids, cat_loc_ids, max_time)

    if not BUILD_PROD_SNAPSHOT:
        del cat_item_ids, cat_group_ids, cat_loc_ids
        cat_item_ids = cat_group_ids = cat_loc_ids = None
        gc.collect()

    if RUN_TRAIN_CATBOOST:
        run_train_catboost()

    if RUN_TRAIN_LGBM:
        run_train_lgbm()

    if BUILD_PROD_SNAPSHOT:
        run_build_prod_snapshot(cat_item_ids, cat_group_ids, cat_loc_ids, max_time)


if __name__ == "__main__":
    main()
