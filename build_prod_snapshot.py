"""Пост-тренировочный офлайн-шаг: сборка суточного снимка кандидатов для requests.parquet.

Переиспользует логику Stage 1 на всей доступной истории (cutoff=None, ref_time=max_time)
и сохраняет prod_candidates_snapshot.parquet и prod_requests_meta.parquet для online_pipeline.py.
"""

import pandas as pd
import pyarrow.parquet as pq

from stage1_candidates import (
    CAND_SCHEMA_PROD,
    CATALOG_PATH,
    HISTORY_PATH,
    K_CANDIDATES,
    PQ_BATCH_SIZE,
    REQUESTS_PATH,
    build_candidates_for_window,
    get_max_history_time,
    load_catalog_lookup,
    map_items_to_catalog,
)


def run_build_prod_snapshot(cat_item_ids=None, cat_group_ids=None, cat_loc_ids=None, max_time=None):
    """Собирает суточный снимок кандидатов по requests.parquet для онлайн-ранжировщика.

    Ожидает (опционально — иначе загрузит сам):
        cat_item_ids, cat_group_ids, cat_loc_ids: массивы из load_catalog_lookup();
        max_time (int | None): максимальное время из history.parquet.
    Побочный эффект:
        Записывает prod_candidates_snapshot.parquet и prod_requests_meta.parquet на диск.
    """
    if cat_item_ids is None or cat_group_ids is None or cat_loc_ids is None:
        cat_item_ids, cat_group_ids, cat_loc_ids = load_catalog_lookup(CATALOG_PATH)
        print(f"Каталог загружен: {len(cat_item_ids):,} активных объявлений", flush=True)
    if max_time is None:
        max_time = get_max_history_time(HISTORY_PATH, PQ_BATCH_SIZE)

    print("\n--- 3. Сборка суточного снимка кандидатов для прода (RP3 + EASE^R + Session) ---", flush=True)
    req_schema = pq.ParquetFile(REQUESTS_PATH).schema_arrow.names
    req_cols = ["request_id", "user_id", "anchor_item_id"]
    # В разных версиях датасета колонка времени запроса может называться по-разному
    ts_col = next(
        (c for c in ("anchor_view_offset_us", "event_time_offset_us", "request_time_offset_us") if c in req_schema),
        None,
    )
    if ts_col is not None:
        req_cols.append(ts_col)

    # Неактивные якоря исключаем из расчёта графов; в answer.csv для них останется пустая строка
    requests = pd.read_parquet(REQUESTS_PATH, columns=req_cols)
    anchors = requests["anchor_item_id"].to_numpy(dtype="int64")
    pos, active = map_items_to_catalog(anchors, cat_item_ids)
    snap_req = requests.loc[active, req_cols].copy()
    snap_req["group_id"] = cat_group_ids[pos[active]]
    if ts_col is not None:
        snap_req = snap_req.rename(columns={ts_col: "anchor_time_us"})

    print(f"Запросов с активным якорем: {len(snap_req):,} / {len(requests):,}", flush=True)

    with pq.ParquetWriter("prod_candidates_snapshot.parquet", CAND_SCHEMA_PROD, compression="zstd") as writer:
        written, snap_meta, _ = build_candidates_for_window(
            req_df=snap_req,
            history_path=HISTORY_PATH,
            cat_item_ids=cat_item_ids,
            cat_group_ids=cat_group_ids,
            cat_loc_ids=cat_loc_ids,
            writer=writer,
            schema=CAND_SCHEMA_PROD,
            ref_time=max_time,
            k=K_CANDIDATES,
            cutoff=None,        # берём всю доступную историю без обрезки по дате
            future_df=None,     # таргетов для прода нет — только сборка признаков кандидатов
            label="prod_snap",
        )
    snap_meta.to_parquet("prod_requests_meta.parquet", index=False)
    print(f"Сохранен снимок: prod_candidates_snapshot.parquet ({written:,} строк)", flush=True)


if __name__ == "__main__":
    run_build_prod_snapshot()
