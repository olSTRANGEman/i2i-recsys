"""Загрузка каталога, фильтрация history.parquet и сборка оконных запросов Stage 1."""

import gc
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from stage1_config import (
    EVENT_WEIGHTS,
    INF_AGE_S,
    PQ_BATCH_SIZE,
    REQ_WIN_US,
    W_FAV,
    W_MSG,
    W_VIEW,
)

def load_catalog_lookup(catalog_path):
    """Загружает активный каталог и строит компактные отсортированные массивы для быстрого поиска.

    Ожидает:
        catalog_path (str): путь к catalog.parquet (item_id, microcat_id, region_id, location_id).
    Возвращает:
        tuple(cat_item_ids, cat_group_ids, cat_loc_ids):
        - cat_item_ids (int64[]): отсортированные по возрастанию id активных объявлений;
        - cat_group_ids (int32[]): номер группы (microcat_id, region_id) для каждой позиции;
        - cat_loc_ids (int32[]): location_id (-1, если пропуск).
    """
    cat = (
        pd.read_parquet(catalog_path, columns=["item_id", "microcat_id", "region_id", "location_id"])
        .dropna(subset=["item_id", "microcat_id", "region_id"])
        .drop_duplicates("item_id")
    )
    cat["item_id"] = cat["item_id"].astype(np.int64)
    cat = cat.sort_values("item_id").reset_index(drop=True)

    cat_item_ids = cat["item_id"].to_numpy(dtype=np.int64)
    cat_group_ids = (
        cat.groupby(["microcat_id", "region_id"], sort=False, observed=True)
        .ngroup()
        .to_numpy(dtype=np.int32)
    )
    cat_loc_ids = cat["location_id"].fillna(-1).to_numpy(dtype=np.int32)
    del cat
    gc.collect()
    return cat_item_ids, cat_group_ids, cat_loc_ids


def map_items_to_catalog(item_ids, cat_item_ids):
    """Бинарным поиском сопоставляет массив item_id с отсортированным каталогом.

    Ожидает:
        item_ids (int64[]): проверяемые идентификаторы объявлений;
        cat_item_ids (int64[]): отсортированный массив из load_catalog_lookup().
    Возвращает:
        tuple(pos, valid): индексы в cat_item_ids и булеву маску активных объявлений.
    """
    pos = np.searchsorted(cat_item_ids, item_ids)
    valid = pos < len(cat_item_ids)
    valid[valid] &= cat_item_ids[pos[valid]] == item_ids[valid]
    return pos, valid


def encode_event_weights(et_col):
    """Кодирует строковый столбец event_type в числовые веса (view=1, favorite=3, msg=5).

    Ожидает:
        et_col (pa.Array): колонка event_type из parquet-батча.
    Возвращает:
        np.ndarray[int8]: массив весов той же длины (0 для неизвестных типов событий).
    """
    w = np.zeros(len(et_col), dtype=np.int8)
    for name, weight in EVENT_WEIGHTS.items():
        mask = pc.equal(et_col, name).to_numpy(zero_copy_only=False)
        if mask.any():
            w[mask] = weight
    return w


def get_max_history_time(history_path, pq_batch_size):
    """Потоково находит максимальное время event_time_offset_us в history.parquet.

    Ожидает:
        history_path (str): путь к history.parquet;
        pq_batch_size (int): размер батча чтения PyArrow.
    Возвращает:
        int: максимальная временная метка в микросекундах (точка отсчёта t_max).
    """
    pf = pq.ParquetFile(history_path)
    max_time = None
    for batch in pf.iter_batches(batch_size=pq_batch_size, columns=["event_time_offset_us"]):
        t_max = pc.max(batch.column(0)).as_py()
        if t_max is not None and (max_time is None or t_max > max_time):
            max_time = t_max
    if max_time is None:
        raise ValueError("history.parquet пуст или без event_time_offset_us")
    return int(max_time)


def build_window_requests_and_future(
    history_path, cat_item_ids, cat_group_ids, cutoff, future_end, pq_batch_size, tag
):
    """Формирует запросы и отложенные таргеты для одного временного окна без утечки будущего.

    Ожидает:
        history_path (str): путь к history.parquet;
        cat_item_ids, cat_group_ids: массивы из load_catalog_lookup();
        cutoff (int): граница отсечки (запросы берутся из (cutoff - 6ч, cutoff]);
        future_end (int): конец будущего окна (таргеты first_text_message из (cutoff, future_end]);
        pq_batch_size (int): размер батча чтения;
        tag (str): префикс request_id и логов (например, 'tr_s1').
    Возвращает:
        tuple(requests_df, future_df):
        - requests_df: DataFrame [cutoff_us, request_id, user_id, anchor_item_id, group_id, anchor_time_us];
        - future_df: DataFrame [request_id, user_id, item_id] (только та же группа и item != anchor).
    """
    pf = pq.ParquetFile(history_path)
    win_start = cutoff - REQ_WIN_US
    cols = ["user_id", "item_id", "event_type", "event_time_offset_us"]

    recent_parts = []
    future_parts = []
    seen_rows = 0

    for bi, batch in enumerate(pf.iter_batches(batch_size=pq_batch_size, columns=cols), 1):
        tbl = pa.Table.from_batches([batch]).drop_null()
        seen_rows += tbl.num_rows
        if tbl.num_rows == 0:
            continue

        t = tbl.column("event_time_offset_us").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        in_recent = (t > win_start) & (t <= cutoff)
        in_future = (t > cutoff) & (t <= future_end)
        t_mask = in_recent | in_future
        if not t_mask.any():
            continue

        items = tbl.column("item_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)[t_mask]
        pos, active = map_items_to_catalog(items, cat_item_ids)
        if not active.any():
            continue

        t_f = t[t_mask]
        in_recent_f = in_recent[t_mask]
        in_future_f = in_future[t_mask]
        users = tbl.column("user_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)[t_mask]
        w = encode_event_weights(tbl.column("event_type").filter(pa.array(t_mask)))

        view_mask = in_recent_f & active & (w == W_VIEW)
        if view_mask.any():
            part = pd.DataFrame({
                "user_id": users[view_mask],
                "anchor_item_id": items[view_mask],
                "group_id": cat_group_ids[pos[view_mask]],
                "t": t_f[view_mask],
            })
            part = part.sort_values("t").drop_duplicates(["user_id", "anchor_item_id"], keep="last")
            recent_parts.append(part)

        msg_mask = in_future_f & active & (w == W_MSG)
        if msg_mask.any():
            future_parts.append(
                pd.DataFrame({
                    "user_id": users[msg_mask],
                    "item_id": items[msg_mask],
                    "group_id": cat_group_ids[pos[msg_mask]],
                })
            )

        if bi % 50 == 0:
            print(f"  [{tag}] проход по окну: обработано ~{seen_rows:,} строк", flush=True)

    if not recent_parts or not future_parts:
        return pd.DataFrame(), pd.DataFrame()

    recent_df = (
        pd.concat(recent_parts, ignore_index=True)
        .sort_values("t")
        .drop_duplicates(["user_id", "anchor_item_id"], keep="last")
        .rename(columns={"t": "anchor_time_us"})
        .reset_index(drop=True)
    )
    future_df = pd.concat(future_parts, ignore_index=True).drop_duplicates()

    common_users = np.intersect1d(recent_df["user_id"].to_numpy(), future_df["user_id"].to_numpy())
    recent_df = recent_df[recent_df["user_id"].isin(common_users)].reset_index(drop=True)
    future_df = future_df[future_df["user_id"].isin(common_users)].reset_index(drop=True)

    recent_df["request_id"] = [f"{tag}_{i}" for i in range(len(recent_df))]
    recent_df["cutoff_us"] = int(cutoff)

    future_df = future_df.merge(
        recent_df[["request_id", "user_id", "anchor_item_id", "group_id"]],
        on=["user_id", "group_id"],
        how="inner",
    )
    future_df = future_df[future_df["item_id"] != future_df["anchor_item_id"]][
        ["request_id", "user_id", "item_id"]
    ].reset_index(drop=True)

    valid_rids = future_df["request_id"].unique()
    recent_df = recent_df[recent_df["request_id"].isin(valid_rids)].reset_index(drop=True)

    return (
        recent_df[["cutoff_us", "request_id", "user_id", "anchor_item_id", "group_id", "anchor_time_us"]],
        future_df,
    )


def stream_filtered_history(
    history_path,
    cat_item_ids,
    cat_group_ids,
    needed_groups,
    pq_batch_size,
    ref_time,
    cutoff=None,
    track_users=None,
):
    """Потоково читает только нужные группы из history.parquet и сортирует события по group_id.

    Ожидает:
        history_path (str): путь к history.parquet;
        cat_item_ids, cat_group_ids: массивы из load_catalog_lookup();
        needed_groups (int32[]): уникальные group_id, для которых есть запросы;
        pq_batch_size (int): размер батча чтения;
        ref_time (int): опорное время для расчёта возраста события age в секундах;
        cutoff (int | None): верхняя граница времени (None — вся доступная история для прода);
        track_users (int64[] | None): юзеры, чьи прошлые first_text_message нужно собрать отдельно.
    Возвращает:
        tuple(su, sp, sg, sw, sa, (tm_u, tm_it)): отсортированные по sg массивы user_id,
        позиций в каталоге, group_id, весов событий, возрастов (сек.) и пар уже написанных объявлений.
    """
    pf = pq.ParquetFile(history_path)
    cols = ["user_id", "item_id", "event_type", "event_time_offset_us"]

    max_gid = int(cat_group_ids.max()) + 1 if len(cat_group_ids) else 0
    group_needed_mask = np.zeros(max_gid, dtype=bool)
    group_needed_mask[needed_groups] = True

    u_chunks, pos_chunks, g_chunks, w_chunks, age_chunks = [], [], [], [], []
    msg_u_chunks, msg_it_chunks = [], []

    for batch in pf.iter_batches(batch_size=pq_batch_size, columns=cols):
        tbl = pa.Table.from_batches([batch]).drop_null()
        if tbl.num_rows == 0:
            continue

        t = tbl.column("event_time_offset_us").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        keep = t <= cutoff if cutoff is not None else np.ones(tbl.num_rows, dtype=bool)
        if not keep.any():
            continue

        items = tbl.column("item_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        pos, active = map_items_to_catalog(items, cat_item_ids)
        keep &= active
        if not keep.any():
            continue

        gids = np.full(tbl.num_rows, -1, dtype=np.int32)
        gids[keep] = cat_group_ids[pos[keep]]
        keep &= gids >= 0
        if not keep.any():
            continue
        keep[keep] &= group_needed_mask[gids[keep]]
        if not keep.any():
            continue

        w = encode_event_weights(tbl.column("event_type"))
        keep &= w > 0
        if not keep.any():
            continue

        users = tbl.column("user_id").to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        u_f = users[keep]
        pos_f = pos[keep].astype(np.int32, copy=False)
        g_f = gids[keep]
        w_f = w[keep]
        age_f = np.clip((ref_time - t[keep]) // 1_000_000, 0, int(INF_AGE_S) - 1).astype(np.int32)

        u_chunks.append(u_f)
        pos_chunks.append(pos_f)
        g_chunks.append(g_f)
        w_chunks.append(w_f)
        age_chunks.append(age_f)

        if track_users is not None:
            msg_m = (w_f == W_MSG) & np.isin(u_f, track_users)
            if msg_m.any():
                msg_u_chunks.append(u_f[msg_m])
                msg_it_chunks.append(cat_item_ids[pos_f[msg_m]])

    if not u_chunks:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_i32 = np.empty(0, dtype=np.int32)
        empty_i8 = np.empty(0, dtype=np.int8)
        return empty_i64, empty_i32, empty_i32, empty_i8, empty_i32, (empty_i64, empty_i64)

    h_user = np.concatenate(u_chunks); del u_chunks
    h_pos = np.concatenate(pos_chunks); del pos_chunks
    h_group = np.concatenate(g_chunks); del g_chunks
    h_w = np.concatenate(w_chunks); del w_chunks
    h_age = np.concatenate(age_chunks); del age_chunks

    if msg_u_chunks:
        tm_u = np.concatenate(msg_u_chunks)
        tm_it = np.concatenate(msg_it_chunks)
    else:
        tm_u = np.empty(0, dtype=np.int64)
        tm_it = np.empty(0, dtype=np.int64)
    del msg_u_chunks, msg_it_chunks
    gc.collect()

    order = np.argsort(h_group, kind="mergesort")
    su = h_user[order]; del h_user
    sp = h_pos[order]; del h_pos
    sg = h_group[order]; del h_group
    sw = h_w[order]; del h_w
    sa = h_age[order]; del h_age, order
    gc.collect()
    return su, sp, sg, sw, sa, (tm_u, tm_it)


