"""Стадия 1: офлайн-генерация пула кандидатов внутри групп (microcat_id, region_id).

Собирает кандидатов из нескольких источников: история юзера (кроме объявлений, по которым
уже было сообщение), RP3beta (основной якорь + 10 доп. якорей + сильные действия), EASE^R,
направленный сессионный граф (прямой и обратный), конверсионный граф view/fav -> message (24ч)
и локальный TruncatedSVD (16D). Результат: train_candidates.parquet, train_requests.parquet,
train_targets.parquet.
"""

import gc
import math
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD

# ==================== НАСТРОЙКИ STAGE 1 ====================
TRAIN_SHIFTS = [1, 2, 3, 4, 5] # shift=1 -> валидация, shifts 2..5 -> трейн с затуханием по времени
K_CANDIDATES = 100
SEED = 42

CATALOG_PATH = "catalog.parquet"
HISTORY_PATH = "history.parquet"
REQUESTS_PATH = "requests.parquet"

BATCH_SIZE = 128
MAX_USER_ITEMS = 300
PQ_BATCH_SIZE = 500_000

DECAY_TAU_DAYS = 7.0
SHRINK_DEG = 5.0
USER_DEG_SMOOTH = 3.0
RP3_ALPHA = 0.4
RP3_BETA = 0.6

USER_FAV_CAP = 35
USER_VIEW_CAP = 25
MAX_USER_HIST_TOTAL = 50
USER_VIEW_MAX_AGE_S = 14 * 24 * 3600

MAX_EXTRA_ANCHORS = 10
EXTRA_ANCHOR_WEIGHTS = (0.70, 0.52, 0.40, 0.30, 0.24, 0.19, 0.15, 0.12, 0.10, 0.08)
MULTI_KNN_WEIGHT = 0.6
STRONG_SEL_WEIGHT = 0.15
LOC_BOOST = 0.35
PER_ANCHOR_TOP = 250

# EASE^R внутри группы (с нормировкой по степени юзера и адаптивной регуляризацией)
EASE_MAX_ITEMS = 1500
EASE_MIN_DEG = 2
EASE_LAMBDA_MIN = 150.0
EASE_LAMBDA_MAX = 600.0
EASE_LAMBDA_MULT = 10.0       # масштабируется от средней диагонали матрицы Грама G

# Направленный сессионный граф (прямой/обратный) и конверсионный граф (View/Fav -> Msg за 24ч)
SESSION_WIN_S = 3 * 3600
SESSION_LOOKBACK = 4
SESSION_GAP_TAU_S = 3600.0
SESSION_STEP_DECAY = 0.75
SESS_SHRINK = 5.0
CONV_WIN_S = 24 * 3600
CONV_LOOKBACK = 6
CONV_GAP_TAU_S = 6 * 3600.0
CONV_STEP_DECAY = 0.85
CONV_SHRINK = 3.0
SVD_DIM = 16
USER_SESSION_GAP_S = 1800     # пауза >30 мин делит визиты юзера на отдельные сессии

# Квоты источников + RRF (отбираем по квотам, затем сортируем весь графовый пул по RRF + loc_boost)
QUOTA_RP3 = 45
QUOTA_SESS = 15
QUOTA_EASE = 10
QUOTA_CONV = 15
RRF_K = 40.0
RRF_W_RP3 = 1.0
RRF_W_EASE = 0.55
RRF_W_SESS = 0.65
RRF_W_CONV = 0.60
# ========================================================

DAY_US = 24 * 3600 * 1_000_000
REQ_WIN_US = 6 * 3600 * 1_000_000

W_VIEW = 1
W_FAV = 3
W_MSG = 5
EVENT_WEIGHTS = {"view": W_VIEW, "favorite": W_FAV, "first_text_message": W_MSG}

DECAY_TAU_S = DECAY_TAU_DAYS * 86_400.0
WIN_6H_S = 6 * 3600
WIN_24H_S = 24 * 3600
WIN_3D_S = 3 * 24 * 3600
WIN_28D_S = 28 * 24 * 3600
INF_AGE_S = np.int32(2_000_000_000)

STAT_NAMES = (
    "v_6h", "f_6h", "m_6h",
    "v_24h", "f_24h", "m_24h",
    "v_3d", "f_3d", "m_3d",
    "v_28d", "f_28d", "m_28d",
)

BASE_CAND_FIELDS = [
    ("request_id", pa.string()),
    ("item_id", pa.int64()),
    ("knn_score", pa.float32()),
    ("knn_shrunk", pa.float32()),
    ("rp3_score", pa.float32()),
    ("multi_knn_score", pa.float32()),
    ("multi_rp3_score", pa.float32()),
    ("max_multi_rp3_score", pa.float32()),
    ("multi_knn_hits", pa.int8()),
    ("strong_knn_score", pa.float32()),
    ("strong_multi_knn_score", pa.float32()),
    ("ease_score", pa.float32()),
    ("multi_ease_score", pa.float32()),
    ("is_ease", pa.int8()),
    ("sess_score", pa.float32()),
    ("multi_sess_score", pa.float32()),
    ("sess_bwd_score", pa.float32()),
    ("is_sess", pa.int8()),
    ("conv_score", pa.float32()),
    ("multi_conv_score", pa.float32()),
    ("is_conv", pa.int8()),
    ("svd_anc_cos", pa.float32()),
    ("svd_user_cos", pa.float32()),
    ("knn_item_deg", pa.int32()),
    ("knn_item_strong_deg", pa.int32()),
    ("is_knn", pa.int8()),
    ("is_knn_primary", pa.int8()),
    ("is_user_hist", pa.int8()),
    ("is_pop_loc", pa.int8()),
    ("is_pop_fill", pa.int8()),
    ("same_location", pa.int8()),
    ("u_item_views", pa.int16()),
    ("u_item_favs", pa.int16()),
    ("u_item_last_view_age_h", pa.float32()),
    ("u_item_last_fav_age_h", pa.float32()),
    ("u_item_last_age_h", pa.float32()),
    ("u_item_first_age_h", pa.float32()),
    ("u_item_n_sessions", pa.int16()),
    ("u_item_views_after_fav", pa.int16()),
    ("u_item_step_from_end", pa.int16()),
    ("stage1_rank", pa.int16()),
    ("v_6h", pa.float32()),
    ("f_6h", pa.float32()),
    ("m_6h", pa.float32()),
    ("v_24h", pa.float32()),
    ("f_24h", pa.float32()),
    ("m_24h", pa.float32()),
    ("v_3d", pa.float32()),
    ("f_3d", pa.float32()),
    ("m_3d", pa.float32()),
    ("v_28d", pa.float32()),
    ("f_28d", pa.float32()),
    ("m_28d", pa.float32()),
    ("item_last_age_h", pa.float32()),
    ("item_first_age_h", pa.float32()),
    ("item_last_msg_age_h", pa.float32()),
    ("smart_pop", pa.float32()),
]

CAND_SCHEMA_TRAIN = pa.schema([("cutoff_us", pa.int64())] + BASE_CAND_FIELDS + [("target", pa.int8())])
CAND_SCHEMA_PROD = pa.schema(BASE_CAND_FIELDS)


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


def _dedup_max_by_key(keys, u_codes, it_codes, w_dec):
    """Оставляет максимальный затухающий вес w_dec на каждую уникальную пару (user, item).

    Ожидает:
        keys (int64[]): составной ключ u_code * n_i + it_code;
        u_codes, it_codes (int32[]): локальные коды юзера и объявления;
        w_dec (float32[]): веса событий с временным затуханием.
    Возвращает:
        tuple(u_dedup, it_dedup, max_w_dec): дедуплицированные пары и максимальный вес.
    """
    if len(keys) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    order = np.argsort(keys)
    ks = keys[order]
    first = np.empty(len(ks), dtype=bool)
    first[0] = True
    first[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(first)
    rep = order[starts]
    return (
        u_codes[rep].astype(np.int32, copy=False),
        it_codes[rep].astype(np.int32, copy=False),
        np.maximum.reduceat(w_dec[order], starts),
    )


def dedup_group_interactions(u_raw, pos_raw, w_raw, age_raw):
    """Кодирует юзеров и объявления внутри группы, считает временное затухание и дедуплицирует пары.

    Ожидает:
        u_raw (int64[]), pos_raw (int32[]), w_raw (int8[]), age_raw (int32[]): сырые события группы.
    Возвращает:
        Коды событий (u_codes, it_codes), дедуплицированные все пары (u_dedup, it_dedup, max_w_dec),
        только сильные пары fav/msg (u_s_dedup, it_s_dedup, w_s_dec), степени юзеров user_deg
        и словари обратного отображения (u_uniques, it_uniques).
    """
    u_codes, u_uniques = pd.factorize(u_raw, sort=False)
    it_codes, it_uniques = pd.factorize(pos_raw, sort=False)
    n_u, n_i = len(u_uniques), len(it_uniques)

    decay = np.exp(-age_raw.astype(np.float32) / np.float32(DECAY_TAU_S)).astype(np.float32)
    w_dec = (w_raw.astype(np.float32) * decay).astype(np.float32)
    keys = u_codes.astype(np.int64) * n_i + it_codes.astype(np.int64)

    u_dedup, it_dedup, max_w_dec = _dedup_max_by_key(keys, u_codes, it_codes, w_dec)
    user_deg = np.bincount(u_dedup, minlength=n_u)

    sm = w_raw >= W_FAV
    u_s_dedup, it_s_dedup, w_s_dec = _dedup_max_by_key(keys[sm], u_codes[sm], it_codes[sm], w_dec[sm])
    return (
        u_codes, it_codes,
        u_dedup, it_dedup, max_w_dec,
        u_s_dedup, it_s_dedup, w_s_dec,
        user_deg, u_uniques, it_uniques,
    )


def compute_item_window_stats(it_codes, w_raw, age_raw, u_codes, user_deg, max_user_items, n_i):
    """Считает оконные счётчики событий (6ч/24ч/3д/28д) и возрастные метрики по каждому объявлению группы.

    Ожидает:
        it_codes, w_raw, age_raw, u_codes: события группы;
        user_deg (int[]): число уникальных объявлений у юзера (для фильтрации ботов);
        max_user_items (int): порог фильтрации гиперактивных юзеров;
        n_i (int): число уникальных объявлений в группе.
    Возвращает:
        tuple(stats, item_last_age_h, item_first_age_h, item_last_msg_age_h, smart_pop, pop_28d):
        stats имеет форму (n_i, 12) в порядке (v/f/m) × (6ч/24ч/3д/28д).
    """
    stats = np.zeros((n_i, 12), dtype=np.float32)
    last_age_s = np.full(n_i, INF_AGE_S, dtype=np.int32)
    first_age_s = np.full(n_i, -1, dtype=np.int32)
    last_msg_age_s = np.full(n_i, INF_AGE_S, dtype=np.int32)

    nb = user_deg[u_codes] <= max_user_items
    if nb.any():
        it_nb = it_codes[nb]
        w_nb = w_raw[nb]
        age_nb = age_raw[nb]
        np.minimum.at(last_age_s, it_nb, age_nb)
        np.maximum.at(first_age_s, it_nb, age_nb)
        msg_m = w_nb == W_MSG
        if msg_m.any():
            np.minimum.at(last_msg_age_s, it_nb[msg_m], age_nb[msg_m])

        for wi, max_age in enumerate((WIN_6H_S, WIN_24H_S, WIN_3D_S, WIN_28D_S)):
            m_a = age_nb <= max_age
            if m_a.any():
                it_a = it_nb[m_a]
                w_a = w_nb[m_a]
                stats[:, wi * 3 + 0] = np.bincount(it_a[w_a == W_VIEW], minlength=n_i)
                stats[:, wi * 3 + 1] = np.bincount(it_a[w_a == W_FAV], minlength=n_i)
                stats[:, wi * 3 + 2] = np.bincount(it_a[w_a == W_MSG], minlength=n_i)

    item_last_age_h = np.where(
        last_age_s < INF_AGE_S, last_age_s.astype(np.float32) / np.float32(3600.0), np.nan
    ).astype(np.float32)
    item_first_age_h = np.where(
        first_age_s >= 0, first_age_s.astype(np.float32) / np.float32(3600.0), np.nan
    ).astype(np.float32)
    item_last_msg_age_h = np.where(
        last_msg_age_s < INF_AGE_S, last_msg_age_s.astype(np.float32) / np.float32(3600.0), np.nan
    ).astype(np.float32)

    pop_24h = stats[:, 3] * W_VIEW + stats[:, 4] * W_FAV + stats[:, 5] * W_MSG
    pop_3d = stats[:, 6] * W_VIEW + stats[:, 7] * W_FAV + stats[:, 8] * W_MSG
    pop_28d = stats[:, 9] * W_VIEW + stats[:, 10] * W_FAV + stats[:, 11] * W_MSG
    smart_pop = (pop_24h + 0.5 * pop_3d).astype(np.float32)
    return stats, item_last_age_h, item_first_age_h, item_last_msg_age_h, smart_pop, pop_28d


def build_group_csr_with_stats(u_dedup, it_dedup, max_w_dec, full_user_deg, n_i, max_user_items):
    """Строит разреженную матрицу взаимодействий (users × items) группы и её транспонированную версию.

    Ожидает:
        u_dedup, it_dedup, max_w_dec: дедуплицированные пары и веса с затуханием;
        full_user_deg (int[]): степени юзеров;
        n_i (int): число объявлений в группе;
        max_user_items (int): потолок активности юзера.
    Возвращает:
        tuple(mat_csr, mat_T_csr, item_norm, item_deg): CSR-матрицы, L2-нормы и степени объявлений.
    """
    empty_norm = np.zeros(n_i, dtype=np.float32)
    empty_deg = np.zeros(n_i, dtype=np.int32)
    if len(u_dedup) == 0:
        return None, None, empty_norm, empty_deg

    # Отсекаем ботов/перекупов с >max_user_items уникальными объявлениями и одиночные просмотры
    local_deg = np.bincount(u_dedup, minlength=len(full_user_deg))
    keep = (local_deg[u_dedup] >= 2) & (full_user_deg[u_dedup] <= max_user_items)
    if not keep.any():
        return None, None, empty_norm, empty_deg

    # Делим вес на sqrt(local_deg + smooth), чтобы активные юзеры не забивали со-просмотры
    u_g = u_dedup[keep]
    it_g = it_dedup[keep]
    w_g = (
        max_w_dec[keep]
        / np.sqrt(local_deg[u_g].astype(np.float32) + np.float32(USER_DEG_SMOOTH))
    ).astype(np.float32)

    item_norm = np.sqrt(np.bincount(it_g, weights=w_g.astype(np.float64) ** 2, minlength=n_i)).astype(np.float32)
    item_deg = np.bincount(it_g, minlength=n_i).astype(np.int32)

    u_compact, _ = pd.factorize(u_g, sort=False)
    n_u_compact = int(u_compact.max()) + 1

    mat_csc = csc_matrix((w_g, (u_compact, it_g)), shape=(n_u_compact, n_i), dtype=np.float32)
    return mat_csc.tocsr(), mat_csc.T.tocsr(), item_norm, item_deg


def query_anchor_cache(
    anc_ids,
    mat_csr,
    mat_T_csr,
    item_norm,
    item_deg,
    item_id_by_local,
    item_local_map,
    batch_size,
    top_n,
    compute_extra=True,
):
    """Батчево считает топ-N ближайших объявлений (Item-kNN cosine, shrunk cosine и RP3beta) для списка якорей.

    Ожидает:
        anc_ids (list[int]): глобальные item_id нужных якорей в группе;
        mat_csr, mat_T_csr: CSR-матрицы из build_group_csr_with_stats();
        item_norm, item_deg: L2-нормы и степени объявлений;
        item_id_by_local, item_local_map: маппинг локальный индекс ↔ глобальный item_id;
        batch_size (int), top_n (int): размер батча умножения и число хранимых соседей;
        compute_extra (bool): считать ли дополнительно cosine и shrunk cosine.
    Возвращает:
        dict: {anchor_item_id: (top_ids, top_cos, top_shr, top_rp3)} (или (top_ids, top_rp3) при compute_extra=False).
    """
    cache = {}
    if mat_csr is None or not anc_ids:
        return cache

    valid = [a for a in anc_ids if item_norm[item_local_map[a]] > 0.0]
    if not valid:
        return cache

    shrink_f = np.float32(SHRINK_DEG)
    rp3_alpha = np.float32(RP3_ALPHA)
    rp3_beta = np.float32(RP3_BETA)

    # Сглаживание степеней защищает от случайных совпадений на 1-2 просмотрах;
    # beta > alpha сильнее штрафует популярные объявления («магниты кликов»)
    deg_f = item_deg.astype(np.float32)
    shr_item = np.sqrt(deg_f / (deg_f + shrink_f)).astype(np.float32)
    rp3_denom_c = np.power(deg_f + shrink_f, rp3_beta).astype(np.float32)

    for start in range(0, len(valid), batch_size):
        b_anc = valid[start : start + batch_size]
        b_idx = np.array([item_local_map[a] for a in b_anc], dtype=np.int32)
        # Батчевое разреженное умножение даёт все 3-шаговые связи i -> u -> j сразу для batch_size якорей
        sim_batch = (mat_T_csr[b_idx] @ mat_csr).tocsr()

        for row_i, a_id in enumerate(b_anc):
            rs, re = sim_batch.indptr[row_i], sim_batch.indptr[row_i + 1]
            if rs == re:
                continue
            a_local = int(b_idx[row_i])
            idxs = sim_batch.indices[rs:re]
            dots = sim_batch.data[rs:re]
            not_self = idxs != a_local
            if not not_self.any():
                continue
            idxs = idxs[not_self]
            dots = dots[not_self].astype(np.float32, copy=False)

            norm_a = item_norm[a_local]
            deg_a = deg_f[a_local]
            denom_a = np.float32((deg_a + shrink_f) ** rp3_alpha)
            rp3_all = dots / (denom_a * rp3_denom_c[idxs])

            if len(rp3_all) > top_n:
                part = np.argpartition(-rp3_all, top_n)[:top_n]
                ord_p = part[np.argsort(-rp3_all[part])]
            else:
                ord_p = np.argsort(-rp3_all)

            top_idxs = idxs[ord_p]
            top_dots = dots[ord_p]
            top_rp3 = rp3_all[ord_p].astype(np.float32, copy=False)
            top_ids = item_id_by_local[top_idxs]

            if compute_extra:
                top_cos = (top_dots / np.maximum(norm_a * item_norm[top_idxs], np.float32(1e-12))).astype(np.float32)
                top_shr = (top_cos * shr_item[a_local] * shr_item[top_idxs]).astype(np.float32)
                cache[a_id] = (top_ids, top_cos, top_shr, top_rp3)
            else:
                cache[a_id] = (top_ids, top_rp3)

        del sim_batch
    return cache


def build_ease_for_group(
    u_dedup,
    it_dedup,
    max_w_dec,
    full_user_deg,
    item_deg_knn,
    item_priority,
    item_id_by_local,
    item_local_map,
    anchor_list,
    max_user_items,
    top_n=PER_ANCHOR_TOP,
):
    """Строит линейный автоэнкодер EASE^R внутри группы на топ-EASE_MAX_ITEMS активных объявлениях.

    Ожидает:
        u_dedup, it_dedup, max_w_dec, full_user_deg: взаимодействия группы;
        item_deg_knn (int32[]), item_priority (float32[]): степень и свежая активность (sort_score);
        item_id_by_local, item_local_map: маппинги индексов;
        anchor_list (list[int]): нужные якоря (добавляются в матрицу приоритетно);
        max_user_items (int), top_n (int): лимит активности юзера и размер топ-выдачи на якорь.
    Возвращает:
        tuple(ease_cache, B, ease_id_to_idx): словарь топ-N положительных соседей, полная матрица B
        (с сохранением отрицательных весов антикорреляции) и индекс item_id -> строка/столбец B.
    """
    if len(u_dedup) == 0 or item_deg_knn is None or not anchor_list:
        return {}, None, {}

    eligible = np.flatnonzero(item_deg_knn >= EASE_MIN_DEG)
    if len(eligible) < 3:
        return {}, None, {}

    if len(eligible) <= EASE_MAX_ITEMS:
        sel_locals = eligible.astype(np.int32)
    else:
        anc_elig = [
            item_local_map[a] for a in anchor_list
            if a in item_local_map and item_deg_knn[item_local_map[a]] >= EASE_MIN_DEG
        ]
        anc_elig = np.unique(np.asarray(anc_elig, dtype=np.int32))
        if len(anc_elig) > EASE_MAX_ITEMS // 2:
            anc_elig = anc_elig[np.argsort(-item_priority[anc_elig])[: EASE_MAX_ITEMS // 2]]
        rem = EASE_MAX_ITEMS - len(anc_elig)
        prio_elig = item_priority[eligible]
        if len(anc_elig):
            in_anc = np.isin(eligible, anc_elig)
            other = eligible[~in_anc]
            other_prio = prio_elig[~in_anc]
        else:
            other = eligible
            other_prio = prio_elig
        if len(other) > rem:
            part = np.argpartition(-other_prio, rem)[:rem]
            other_top = other[part]
        else:
            other_top = other
        sel_locals = np.concatenate([anc_elig, other_top.astype(np.int32)])

    M = len(sel_locals)
    if M < 3:
        return {}, None, {}

    n_i = len(item_id_by_local)
    local_to_ease = np.full(n_i, -1, dtype=np.int32)
    local_to_ease[sel_locals] = np.arange(M, dtype=np.int32)

    e_col = local_to_ease[it_dedup]
    keep = (e_col >= 0) & (full_user_deg[u_dedup] <= max_user_items)
    if not keep.any():
        return {}, None, {}

    u_e = u_dedup[keep]
    c_e = e_col[keep]
    u_local_deg = np.bincount(u_e)
    keep2 = u_local_deg[u_e] >= 2
    if not keep2.any():
        return {}, None, {}

    u_e = u_e[keep2]
    c_e = c_e[keep2]
    u_norm = np.sqrt(u_local_deg[u_e].astype(np.float32) + np.float32(USER_DEG_SMOOTH))
    w_e = np.sqrt(np.maximum(max_w_dec[keep][keep2], np.float32(0.0)) / u_norm).astype(np.float32)

    u_comp, _ = pd.factorize(u_e, sort=False)
    n_u_c = int(u_comp.max()) + 1
    X_ease = csc_matrix((w_e, (u_comp, c_e)), shape=(n_u_c, M), dtype=np.float32)

    # Адаптивная L2-регуляризация не даёт переобучиться на редких группах и не душит плотные
    G = (X_ease.T @ X_ease).toarray()
    del X_ease
    diag_idx = np.arange(M)
    mean_diag = float(np.mean(G[diag_idx, diag_idx]))
    lam = float(np.clip(EASE_LAMBDA_MULT * mean_diag, EASE_LAMBDA_MIN, EASE_LAMBDA_MAX))
    G[diag_idx, diag_idx] += np.float32(lam)

    try:
        c_fac, lower = cho_factor(G, overwrite_a=True, check_finite=False)
        P = cho_solve((c_fac, lower), np.eye(M, dtype=np.float32), check_finite=False)
        del c_fac
    except Exception:
        return {}, None, {}

    diag_p = np.maximum(np.diag(P), np.float32(1e-12))
    B = P / (-diag_p)
    del P
    B[diag_idx, diag_idx] = np.float32(0.0)

    ease_item_ids = item_id_by_local[sel_locals]
    ease_id_to_idx = {int(it_id): i for i, it_id in enumerate(ease_item_ids.tolist())}

    ease_cache = {}
    for a_id in anchor_list:
        ea = ease_id_to_idx.get(a_id)
        if ea is None:
            continue
        row = B[ea]
        pos_idx = np.flatnonzero(row > 0.0)
        if len(pos_idx) == 0:
            continue
        pos_vals = row[pos_idx]
        if len(pos_vals) > top_n:
            part = np.argpartition(-pos_vals, top_n)[:top_n]
            ord_p = part[np.argsort(-pos_vals[part])]
        else:
            ord_p = np.argsort(-pos_vals)
        top_e = pos_idx[ord_p]
        ease_cache[a_id] = (ease_item_ids[top_e], pos_vals[ord_p].astype(np.float32, copy=False))

    return ease_cache, B, ease_id_to_idx


def _extract_csr_cache(mat_csr, anchor_list, item_local_map, item_id_by_local, top_n):
    """Извлекает из разреженной item-item матрицы топ-N соседей для каждого якоря из anchor_list."""
    cache = {}
    if mat_csr is None:
        return cache
    for a_id in anchor_list:
        a_loc = item_local_map.get(a_id)
        if a_loc is None:
            continue
        rs, re = mat_csr.indptr[a_loc], mat_csr.indptr[a_loc + 1]
        if rs == re:
            continue
        idxs = mat_csr.indices[rs:re]
        sc = mat_csr.data[rs:re]
        if len(sc) > top_n:
            part = np.argpartition(-sc, top_n)[:top_n]
            ord_p = part[np.argsort(-sc[part])]
        else:
            ord_p = np.argsort(-sc)
        cache[a_id] = (item_id_by_local[idxs[ord_p]], sc[ord_p].astype(np.float32, copy=False))
    return cache


def _normalize_graph_csr(rows, cols, vals, n_i, shrink):
    """Собирает взвешенный граф (n_i × n_i) в CSR и нормирует рёбра по sqrt(out_w + shrink) * sqrt(in_w + shrink)."""
    mat = csr_matrix((vals, (rows, cols)), shape=(n_i, n_i), dtype=np.float32)
    mat.sum_duplicates()
    shrink_f = np.float32(shrink)
    out_w = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    in_w = np.asarray(mat.sum(axis=0)).ravel().astype(np.float32)
    out_den = np.sqrt(out_w + shrink_f).astype(np.float32)
    in_den = np.sqrt(in_w + shrink_f).astype(np.float32)
    row_nnz = np.diff(mat.indptr)
    row_ids = np.repeat(np.arange(n_i, dtype=np.int32), row_nnz)
    mat.data /= (out_den[row_ids] * in_den[mat.indices])
    return mat


def build_session_and_conv_graphs(
    u_codes,
    it_codes,
    w_raw,
    age_raw,
    user_deg,
    max_user_items,
    n_i,
    item_id_by_local,
    item_local_map,
    anchor_list,
    top_n=PER_ANCHOR_TOP,
):
    """Строит два направленных графа за один проход по хронологическим событиям группы:
    сессионный (окно 3ч, прямой A->B и обратный B->A) и конверсионный (view/fav -> msg за 24ч).

    Ожидает:
        u_codes, it_codes, w_raw, age_raw: события группы;
        user_deg, max_user_items, n_i: степени юзеров и размер группы;
        item_id_by_local, item_local_map, anchor_list, top_n: маппинги и нужные якоря.
    Возвращает:
        tuple(sess_cache, sess_bwd_cache, conv_cache): словари {anchor_id: (top_ids, top_scores)}.
    """
    if len(u_codes) == 0 or not anchor_list:
        return {}, {}, {}

    nb = (user_deg[u_codes] >= 2) & (user_deg[u_codes] <= max_user_items)
    if not nb.any():
        return {}, {}, {}

    su = u_codes[nb]
    sit = it_codes[nb]
    sw = w_raw[nb]
    sa = age_raw[nb]

    ord_ev = np.lexsort((-sa, su))
    su = su[ord_ev]
    sit = sit[ord_ev]
    sw = sw[ord_ev]
    sa = sa[ord_ev]

    if len(su) > 1:
        run_start = np.empty(len(su), dtype=bool)
        run_start[0] = True
        run_start[1:] = (su[1:] != su[:-1]) | (sit[1:] != sit[:-1])
        starts = np.flatnonzero(run_start)
        ends = np.append(starts[1:], len(su)) - 1
        su = su[ends]
        sit = sit[ends]
        sa = sa[ends]
        sw = np.maximum.reduceat(sw, starts)

    if len(su) < 2:
        return {}, {}, {}

    u_norm = (1.0 / np.sqrt(user_deg.astype(np.float32) + np.float32(USER_DEG_SMOOTH))).astype(np.float32)
    gap_tau = np.float32(SESSION_GAP_TAU_S)
    dec_tau = np.float32(DECAY_TAU_S)
    step_dec = np.float32(SESSION_STEP_DECAY)
    conv_gap_tau = np.float32(CONV_GAP_TAU_S)
    conv_step_dec = np.float32(CONV_STEP_DECAY)

    src_parts, dst_parts, w_parts = [], [], []
    c_src_parts, c_dst_parts, c_w_parts = [], [], []

    max_lag = max(SESSION_LOOKBACK, CONV_LOOKBACK)
    for d in range(1, max_lag + 1):
        if len(su) <= d:
            break
        dt = sa[:-d] - sa[d:]
        same_u_diff_i = (su[:-d] == su[d:]) & (sit[:-d] != sit[d:])

        if d <= SESSION_LOOKBACK:
            valid = same_u_diff_i & (dt <= SESSION_WIN_S)
            if valid.any():
                v_dt = dt[valid].astype(np.float32)
                v_age = sa[d:][valid].astype(np.float32)
                v_w = (
                    sw[d:][valid].astype(np.float32)
                    * np.exp(-v_dt / gap_tau)
                    * np.exp(-v_age / dec_tau)
                    * (step_dec ** (d - 1))
                    * u_norm[su[d:][valid]]
                ).astype(np.float32)
                src_parts.append(sit[:-d][valid])
                dst_parts.append(sit[d:][valid])
                w_parts.append(v_w)

        if d <= CONV_LOOKBACK:
            c_valid = same_u_diff_i & (sw[d:] == W_MSG) & (dt <= CONV_WIN_S)
            if c_valid.any():
                cv_dt = dt[c_valid].astype(np.float32)
                cv_age = sa[d:][c_valid].astype(np.float32)
                cv_w = (
                    np.exp(-cv_dt / conv_gap_tau)
                    * np.exp(-cv_age / dec_tau)
                    * (conv_step_dec ** (d - 1))
                    * u_norm[su[d:][c_valid]]
                ).astype(np.float32)
                c_src_parts.append(sit[:-d][c_valid])
                c_dst_parts.append(sit[d:][c_valid])
                c_w_parts.append(cv_w)

    sess_cache, sess_bwd_cache, conv_cache = {}, {}, {}
    if src_parts:
        sess_csr = _normalize_graph_csr(
            np.concatenate(src_parts), np.concatenate(dst_parts), np.concatenate(w_parts), n_i, SESS_SHRINK
        )
        sess_cache = _extract_csr_cache(sess_csr, anchor_list, item_local_map, item_id_by_local, top_n)
        sess_bwd_csr = sess_csr.T.tocsr()
        sess_bwd_cache = _extract_csr_cache(sess_bwd_csr, anchor_list, item_local_map, item_id_by_local, top_n)
        del sess_csr, sess_bwd_csr

    if c_src_parts:
        conv_csr = _normalize_graph_csr(
            np.concatenate(c_src_parts), np.concatenate(c_dst_parts), np.concatenate(c_w_parts), n_i, CONV_SHRINK
        )
        conv_cache = _extract_csr_cache(conv_csr, anchor_list, item_local_map, item_id_by_local, top_n)
        del conv_csr

    return sess_cache, sess_bwd_cache, conv_cache


def build_svd_for_group(mat_csr, dim=SVD_DIM):
    """Считает компактные L2-нормированные эмбеддинги объявлений через TruncatedSVD по матрице группы.

    Ожидает:
        mat_csr (csr_matrix): матрица (users × items) группы;
        dim (int): целевая размерность (по умолчанию 16).
    Возвращает:
        np.ndarray[float32] формы (n_i, n_comp) или None, если группа слишком мала.
    """
    if mat_csr is None:
        return None
    n_u, n_i = mat_csr.shape
    if n_u < 16 or n_i < 16:
        return None
    n_comp = min(dim, n_u - 2, n_i - 2)
    if n_comp < 4:
        return None
    try:
        svd = TruncatedSVD(n_components=n_comp, n_iter=3, random_state=SEED)
        svd.fit(mat_csr)
        V = svd.components_.T.astype(np.float32, copy=True)
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0).astype(np.float32)
        V /= norms
        return V
    except Exception:
        return None


def build_candidates_for_window(
    req_df,
    history_path,
    cat_item_ids,
    cat_group_ids,
    cat_loc_ids,
    writer,
    schema,
    ref_time,
    k=K_CANDIDATES,
    batch_size=BATCH_SIZE,
    max_user_items=MAX_USER_ITEMS,
    pq_batch_size=PQ_BATCH_SIZE,
    cutoff=None,
    future_df=None,
    label="offline",
):
    """Генерирует пул кандидатов и сырые признаки для одного окна запросов, записывая результат в ParquetWriter.

    Ожидает:
        req_df (DataFrame): запросы [request_id, user_id, anchor_item_id, group_id, (anchor_time_us)];
        history_path (str): путь к history.parquet;
        cat_item_ids, cat_group_ids, cat_loc_ids: массивы из load_catalog_lookup();
        writer (pq.ParquetWriter), schema (pa.Schema): выходной parquet-писатель и его схема;
        ref_time (int): точка отсчёта для расчёта возрастов фичей;
        k (int): размер пула кандидатов на запрос;
        cutoff (int | None): отсечка времени истории (None — вся история для прода);
        future_df (DataFrame | None): будущие таргеты для разметки и лога Recall@K (None в проде).
    Возвращает:
        tuple(written_rows, meta_df, future_df): число записанных строк, метаданные запросов и очищенные таргеты.
    """
    is_labeled = future_df is not None
    needed_groups = np.unique(req_df["group_id"].to_numpy(dtype=np.int32))
    track_users = np.unique(req_df["user_id"].to_numpy(dtype=np.int64)) if is_labeled else None

    t0 = time.time()
    h_user, h_pos, h_group, h_w, h_age, (tm_u, tm_it) = stream_filtered_history(
        history_path=history_path,
        cat_item_ids=cat_item_ids,
        cat_group_ids=cat_group_ids,
        needed_groups=needed_groups,
        pq_batch_size=pq_batch_size,
        ref_time=ref_time,
        cutoff=cutoff,
        track_users=track_users,
    )
    print(f"  [{label}] история загружена: {len(h_user):,} строк за {time.time() - t0:.1f}с", flush=True)

    targets_by_req = {}
    if is_labeled:
        if len(tm_u):
            msg_df = pd.DataFrame({"user_id": tm_u, "item_id": tm_it}).drop_duplicates()
            merged = future_df.merge(msg_df.assign(_seen=1), on=["user_id", "item_id"], how="left")
            future_df = merged[merged["_seen"].isna()][["request_id", "user_id", "item_id"]]
        del tm_u, tm_it

        for rid, grp in future_df.groupby("request_id", sort=False):
            targets_by_req[rid] = set(grp["item_id"].to_numpy(dtype=np.int64).tolist())

        req_df = req_df[req_df["request_id"].isin(targets_by_req)].reset_index(drop=True)
        needed_groups = np.unique(req_df["group_id"].to_numpy(dtype=np.int32))

    if req_df.empty:
        return 0, pd.DataFrame(), pd.DataFrame()

    if len(h_group):
        uniq_g, g_starts, g_counts = np.unique(h_group, return_index=True, return_counts=True)
        group_slices = {int(g): (int(s), int(s + c)) for g, s, c in zip(uniq_g, g_starts, g_counts)}
    else:
        group_slices = {}

    cat_order = np.argsort(cat_group_ids, kind="mergesort")
    cat_g_sorted = cat_group_ids[cat_order]
    c_uniq_g, c_starts, c_counts = np.unique(cat_g_sorted, return_index=True, return_counts=True)
    cat_slices = {int(g): (int(s), int(s + c)) for g, s, c in zip(c_uniq_g, c_starts, c_counts)}
    cat_pos_sorted = cat_order.astype(np.int32)

    anc_pos_all, _ = map_items_to_catalog(req_df["anchor_item_id"].to_numpy(dtype=np.int64), cat_item_ids)
    req_df = req_df.copy()
    req_df["anc_loc_id"] = cat_loc_ids[anc_pos_all]

    req_meta_rows = []
    rec_uhist = rec_rp3_pm = rec_ease = rec_sess = rec_all_g = rec_total = 0.0
    n_eval = 0
    written_rows = 0

    req_grouped = req_df.groupby("group_id", sort=False)
    n_groups = len(needed_groups)
    cutoff_val = int(cutoff) if cutoff is not None else 0
    ref_sec = ref_time // 1_000_000
    inf_val = int(INF_AGE_S)

    for gi, (g_id, req_g) in enumerate(req_grouped, 1):
        g_id = int(g_id)
        req_uids = req_g["user_id"].to_numpy(dtype=np.int64)
        req_anchors = req_g["anchor_item_id"].to_numpy(dtype=np.int64)
        req_anc_locs = req_g["anc_loc_id"].to_numpy(dtype=np.int32)
        req_ids = req_g["request_id"].astype(str).to_numpy()
        req_times = req_g["anchor_time_us"].to_numpy(dtype=np.int64) if "anchor_time_us" in req_g.columns else None
        unique_req_uids = np.unique(req_uids)

        user_messaged = {}
        user_item_hist = {}
        u_deg_map = {}

        item_id_by_local = np.empty(0, dtype=np.int64)
        item_loc_by_local = np.empty(0, dtype=np.int32)
        item_local_map = {}
        item_stats = None
        item_last_age_h = None
        item_first_age_h = None
        item_last_msg_age_h = None
        smart_pop = None
        group_v28 = 0.0
        group_m28 = 0.0
        group_n_items = float(cat_slices[g_id][1] - cat_slices[g_id][0]) if g_id in cat_slices else 0.0
        user_group_views = {}
        user_group_favs = {}
        user_item_step = {}
        item_deg_knn = None
        item_deg_strong = None
        top_pop_global = np.empty(0, dtype=np.int64)
        pop_by_loc = {}
        mat_csr = mat_T_csr = None
        item_norm = None
        s_mat_csr = s_mat_T_csr = None
        s_item_norm = None

        u_codes = it_codes = u_dedup = it_dedup = max_w_dec = user_deg = None
        w_raw_g = age_raw_g = None
        n_i = 0

        sl = group_slices.get(g_id)
        if sl is not None:
            s, e = sl
            u_raw = h_user[s:e]
            pos_raw = h_pos[s:e]
            w_raw_g = h_w[s:e]
            age_raw_g = h_age[s:e]

            req_ev_mask = np.isin(u_raw, unique_req_uids)
            if req_ev_mask.any():
                ru_arr = u_raw[req_ev_mask]
                rit_arr = cat_item_ids[pos_raw[req_ev_mask]]
                rw_arr = w_raw_g[req_ev_mask]
                ra_arr = age_raw_g[req_ev_mask]
                # Сортируем события юзера хронологически (от старых к новым: -age по возрастанию)
                ord_req = np.lexsort((-ra_arr, ru_arr))
                ru_l = ru_arr[ord_req].tolist()
                rit_l = rit_arr[ord_req].tolist()
                rw_l = rw_arr[ord_req].tolist()
                ra_l = ra_arr[ord_req].tolist()
                # st = [views, favs, last_v_age, last_f_age, last_any_age, first_any_age, n_sess, prev_age, v_after_fav]
                for uid, cid_i, w_i, a_i in zip(ru_l, rit_l, rw_l, ra_l):
                    if w_i == W_MSG:
                        user_messaged.setdefault(uid, set()).add(cid_i)
                    u_dict = user_item_hist.get(uid)
                    if u_dict is None:
                        u_dict = {}
                        user_item_hist[uid] = u_dict
                    st = u_dict.get(cid_i)
                    if st is None:
                        st = [0, 0, inf_val, inf_val, a_i, a_i, 1, a_i, 0]
                        u_dict[cid_i] = st
                    else:
                        if a_i < st[4]:
                            st[4] = a_i
                        if a_i > st[5]:
                            st[5] = a_i
                        if st[7] - a_i > USER_SESSION_GAP_S:
                            st[6] += 1
                        st[7] = a_i
                    if w_i == W_VIEW:
                        st[0] += 1
                        user_group_views[uid] = user_group_views.get(uid, 0) + 1
                        if st[1] > 0:
                            st[8] += 1
                        if a_i < st[2]:
                            st[2] = a_i
                    elif w_i == W_FAV:
                        st[1] += 1
                        user_group_favs[uid] = user_group_favs.get(uid, 0) + 1
                        if a_i < st[3]:
                            st[3] = a_i

                # Позиция объявления с конца истории юзера в группе (1 = самое недавнее)
                for uid, u_dict in user_item_hist.items():
                    ordered_u = sorted(u_dict.items(), key=lambda kv: kv[1][4])
                    user_item_step[uid] = {cid_i: step_i for step_i, (cid_i, _) in enumerate(ordered_u, 1)}

            (
                u_codes, it_codes,
                u_dedup, it_dedup, max_w_dec,
                u_s_dedup, it_s_dedup, w_s_dec,
                user_deg, u_uniques, it_uniques,
            ) = dedup_group_interactions(u_raw, pos_raw, w_raw_g, age_raw_g)

            n_i = len(it_uniques)
            item_id_by_local = cat_item_ids[it_uniques]
            item_loc_by_local = cat_loc_ids[it_uniques]
            item_local_map = {int(it_id): i for i, it_id in enumerate(item_id_by_local)}

            u_deg_mask = np.isin(u_uniques, unique_req_uids)
            if u_deg_mask.any():
                u_deg_map = dict(zip(u_uniques[u_deg_mask].tolist(), user_deg[u_deg_mask].tolist()))

            item_stats, item_last_age_h, item_first_age_h, item_last_msg_age_h, smart_pop, pop_28d = compute_item_window_stats(
                it_codes, w_raw_g, age_raw_g, u_codes, user_deg, max_user_items, n_i
            )
            group_v28 = float(item_stats[:, 9].sum())
            group_m28 = float(item_stats[:, 11].sum())

            max_blocked = max((len(v) for v in user_messaged.values()), default=0)
            need_pop = k + 1 + max_blocked

            sort_score = smart_pop + np.float32(1e-4) * pop_28d
            top_pop_global = item_id_by_local[np.argsort(-sort_score)[:need_pop]]

            needed_locs = np.unique(req_anc_locs[req_anc_locs >= 0])
            if len(needed_locs):
                in_needed = np.isin(item_loc_by_local, needed_locs)
                if in_needed.any():
                    cand_idx = np.flatnonzero(in_needed)
                    ord_l = np.lexsort((-sort_score[cand_idx], item_loc_by_local[cand_idx]))
                    cand_sorted = cand_idx[ord_l]
                    locs_sorted = item_loc_by_local[cand_sorted]
                    uniq_l, l_starts, l_counts = np.unique(locs_sorted, return_index=True, return_counts=True)
                    for l_val, ls, lc in zip(uniq_l, l_starts, l_counts):
                        pop_by_loc[int(l_val)] = item_id_by_local[cand_sorted[ls : ls + min(int(lc), need_pop)]]

            mat_csr, mat_T_csr, item_norm, item_deg_knn = build_group_csr_with_stats(
                u_dedup, it_dedup, max_w_dec, user_deg, n_i, max_user_items=max_user_items
            )
            s_mat_csr, s_mat_T_csr, s_item_norm, item_deg_strong = build_group_csr_with_stats(
                u_s_dedup, it_s_dedup, w_s_dec, user_deg, n_i, max_user_items=max_user_items
            )
        else:
            need_pop = k + 1

        cold_global = np.empty(0, dtype=np.int64)
        cold_by_loc = {}
        cold_loc_map = {}
        if len(top_pop_global) < need_pop and g_id in cat_slices:
            cs, ce = cat_slices[g_id]
            all_cat_pos = cat_pos_sorted[cs:ce]
            all_cat_items = cat_item_ids[all_cat_pos]
            all_cat_locs = cat_loc_ids[all_cat_pos]
            if len(item_id_by_local):
                cold_mask = ~np.isin(all_cat_items, item_id_by_local)
                cold_items = all_cat_items[cold_mask]
                cold_locs = all_cat_locs[cold_mask]
            else:
                cold_items = all_cat_items
                cold_locs = all_cat_locs
            cold_global = cold_items[:need_pop]
            cold_loc_map = dict(zip(cold_global.tolist(), cold_locs[:need_pop].tolist()))
            needed_locs = np.unique(req_anc_locs[req_anc_locs >= 0])
            if len(needed_locs) and len(cold_items):
                in_n = np.isin(cold_locs, needed_locs)
                if in_n.any():
                    ci_n = cold_items[in_n]
                    cl_n = cold_locs[in_n]
                    ord_c = np.argsort(cl_n, kind="mergesort")
                    ci_s, cl_s = ci_n[ord_c], cl_n[ord_c]
                    ul, ls_arr, lc_arr = np.unique(cl_s, return_index=True, return_counts=True)
                    for lv, lsi, lci in zip(ul, ls_arr, lc_arr):
                        sl_items = ci_s[lsi : lsi + min(int(lci), need_pop)]
                        cold_by_loc[int(lv)] = sl_items
                        for it_x in sl_items.tolist():
                            cold_loc_map[it_x] = int(lv)

        req_extra_anchors = []
        unique_needed_anchors = set()
        for r_idx in range(len(req_ids)):
            uid = int(req_uids[r_idx])
            anc_id = int(req_anchors[r_idx])
            blocked = user_messaged.get(uid, ())
            if anc_id in item_local_map:
                unique_needed_anchors.add(anc_id)
            uhist = user_item_hist.get(uid)
            ex_list = []
            if uhist:
                candidates_ex = []
                for cid, st in uhist.items():
                    if cid == anc_id or cid not in item_local_map:
                        continue
                    prio = 1.0 + (0.35 if st[1] > 0 else 0.0) + (0.35 if cid in blocked else 0.0)
                    candidates_ex.append((st[4] / prio, cid))
                candidates_ex.sort(key=lambda x: x[0])
                ex_list = [cid for _, cid in candidates_ex[:MAX_EXTRA_ANCHORS]]
                unique_needed_anchors.update(ex_list)
            req_extra_anchors.append(ex_list)

        # Сортируем якоря ради детерминированного порядка между запусками
        anchor_list = sorted(unique_needed_anchors)

        anchor_sim_cache = query_anchor_cache(
            anchor_list, mat_csr, mat_T_csr, item_norm, item_deg_knn,
            item_id_by_local, item_local_map, batch_size, PER_ANCHOR_TOP, compute_extra=True,
        )
        strong_sim_cache = query_anchor_cache(
            anchor_list, s_mat_csr, s_mat_T_csr, s_item_norm, item_deg_strong,
            item_id_by_local, item_local_map, batch_size, PER_ANCHOR_TOP, compute_extra=False,
        )

        if sl is not None and anchor_list:
            ease_sim_cache, ease_B, ease_id_to_idx = build_ease_for_group(
                u_dedup, it_dedup, max_w_dec, user_deg, item_deg_knn, sort_score,
                item_id_by_local, item_local_map, anchor_list, max_user_items, top_n=PER_ANCHOR_TOP,
            )
            sess_sim_cache, sess_bwd_cache, conv_sim_cache = build_session_and_conv_graphs(
                u_codes, it_codes, w_raw_g, age_raw_g, user_deg, max_user_items,
                n_i, item_id_by_local, item_local_map, anchor_list, top_n=PER_ANCHOR_TOP,
            )
            svd_V = build_svd_for_group(mat_csr, dim=SVD_DIM)
        else:
            ease_sim_cache, ease_B, ease_id_to_idx = {}, None, {}
            sess_sim_cache, sess_bwd_cache, conv_sim_cache = {}, {}, {}
            svd_V = None

        out_buf = {field.name: [] for field in schema}

        def _cache_to_dict(cache, key):
            entry = cache.get(key)
            return dict(zip(entry[0].tolist(), entry[1].tolist())) if entry is not None else {}

        def _build_ranked(primary, multi, anc_id, blocked):
            scored = []
            for c in set(primary.keys()) | set(multi.keys()):
                if c == anc_id or c in blocked:
                    continue
                sc = primary.get(c, 0.0) + MULTI_KNN_WEIGHT * multi.get(c, 0.0)
                if sc > 0.0:
                    scored.append((sc, c))
            scored.sort(key=lambda x: (-x[0], x[1]))
            return scored, {c: rk for rk, (_, c) in enumerate(scored, 1)}

        def _fill_fallback(ordered_cids, picked, source, anc_id, blocked, k_lim, *tag_sets):
            if len(ordered_cids) >= k_lim or len(source) == 0:
                return
            for cid in source:
                cid_i = int(cid)
                if cid_i == anc_id or cid_i in blocked or cid_i in picked:
                    continue
                picked.add(cid_i)
                for ts in tag_sets:
                    ts.add(cid_i)
                ordered_cids.append(cid_i)
                if len(ordered_cids) >= k_lim:
                    break

        for r_idx in range(len(req_ids)):
            rid = req_ids[r_idx]
            uid = int(req_uids[r_idx])
            anc_id = int(req_anchors[r_idx])
            anc_loc = int(req_anc_locs[r_idx])
            blocked = user_messaged.get(uid, ())
            uhist = user_item_hist.get(uid, {})
            ex_anchors = req_extra_anchors[r_idx]

            if req_times is not None:
                anc_hour = int((int(req_times[r_idx]) // 3_600_000_000) % 24)
            else:
                st_anc = uhist.get(anc_id)
                if st_anc is not None and st_anc[2] < inf_val:
                    anc_hour = int(((ref_sec - st_anc[2]) // 3600) % 24)
                elif st_anc is not None and st_anc[4] < inf_val:
                    anc_hour = int(((ref_sec - st_anc[4]) // 3600) % 24)
                else:
                    anc_hour = -1

            anc_li = item_local_map.get(anc_id)
            st_u_anc = uhist.get(anc_id)
            meta = {
                "request_id": rid,
                "user_id": uid,
                "anchor_item_id": anc_id,
                "anchor_hour": anc_hour,
                "u_group_items": int(u_deg_map.get(uid, 0)),
                "u_group_msgs": int(len(blocked)),
                "u_group_views": float(user_group_views.get(uid, 0)),
                "u_group_favs": float(user_group_favs.get(uid, 0)),
                "u_anc_views": float(st_u_anc[0]) if st_u_anc is not None else 0.0,
                "u_anc_favs": float(st_u_anc[1]) if st_u_anc is not None else 0.0,
                "u_anc_last_age_h": (float(st_u_anc[4]) / 3600.0) if (st_u_anc is not None and st_u_anc[4] < inf_val) else float("nan"),
                "group_n_items": group_n_items,
                "group_v28": group_v28,
                "group_m28": group_m28,
            }
            if is_labeled:
                meta["cutoff_us"] = cutoff_val
            if anc_li is not None and item_stats is not None:
                for si, sname in enumerate(STAT_NAMES):
                    meta[f"anc_{sname}"] = float(item_stats[anc_li, si])
                meta["anc_last_age_h"] = float(item_last_age_h[anc_li])
                meta["anc_smart_pop"] = float(smart_pop[anc_li])
            else:
                for sname in STAT_NAMES:
                    meta[f"anc_{sname}"] = 0.0
                meta["anc_last_age_h"] = float("nan")
                meta["anc_smart_pop"] = 0.0
            req_meta_rows.append(meta)

            ordered_cids = []
            picked = set()
            uhist_src = set()
            poploc_src = set()
            popfill_src = set()

            uh_limit = min(k, MAX_USER_HIST_TOTAL)
            if uhist:
                fav_cands = [
                    (st[3], cid) for cid, st in uhist.items()
                    if st[1] > 0 and cid != anc_id and cid not in blocked
                ]
                fav_cands.sort(key=lambda x: x[0])
                for _, cid_i in fav_cands[: min(USER_FAV_CAP, uh_limit)]:
                    picked.add(cid_i); uhist_src.add(cid_i); ordered_cids.append(cid_i)
                    if len(ordered_cids) >= uh_limit:
                        break

                if len(ordered_cids) < uh_limit:
                    rem_uh = min(USER_VIEW_CAP, uh_limit - len(ordered_cids))
                    view_cands = [
                        (st[2] / (1.0 + 0.5 * math.log1p(max(st[0] - 1, 0))), cid)
                        for cid, st in uhist.items()
                        if st[1] == 0 and st[0] > 0 and st[2] <= USER_VIEW_MAX_AGE_S
                        and cid != anc_id and cid not in blocked and cid not in picked
                    ]
                    view_cands.sort(key=lambda x: x[0])
                    for _, cid_i in view_cands[:rem_uh]:
                        picked.add(cid_i); uhist_src.add(cid_i); ordered_cids.append(cid_i)
                        if len(ordered_cids) >= uh_limit:
                            break

            primary_cos, primary_shr, primary_rp3 = {}, {}, {}
            p_entry = anchor_sim_cache.get(anc_id)
            if p_entry is not None:
                p_ids_l = p_entry[0].tolist()
                primary_cos = dict(zip(p_ids_l, p_entry[1].tolist()))
                primary_shr = dict(zip(p_ids_l, p_entry[2].tolist()))
                primary_rp3 = dict(zip(p_ids_l, p_entry[3].tolist()))

            strong_p = _cache_to_dict(strong_sim_cache, anc_id)
            ease_p = _cache_to_dict(ease_sim_cache, anc_id)
            sess_p = _cache_to_dict(sess_sim_cache, anc_id)
            sess_bwd_p = _cache_to_dict(sess_bwd_cache, anc_id)
            conv_p = _cache_to_dict(conv_sim_cache, anc_id)

            multi_cos, multi_rp3, max_multi_rp3, multi_hits = {}, {}, {}, {}
            multi_strong, multi_ease, multi_sess, multi_conv = {}, {}, {}, {}
            for wi, ex_id in enumerate(ex_anchors):
                ew = EXTRA_ANCHOR_WEIGHTS[wi]
                ex_entry = anchor_sim_cache.get(ex_id)
                if ex_entry is not None:
                    for cid_i, c_sc, r_sc in zip(ex_entry[0].tolist(), ex_entry[1].tolist(), ex_entry[3].tolist()):
                        multi_cos[cid_i] = multi_cos.get(cid_i, 0.0) + ew * c_sc
                        multi_rp3[cid_i] = multi_rp3.get(cid_i, 0.0) + ew * r_sc
                        if r_sc > max_multi_rp3.get(cid_i, 0.0):
                            max_multi_rp3[cid_i] = r_sc
                        multi_hits[cid_i] = multi_hits.get(cid_i, 0) + 1
                for cache_m, dst_m in (
                    (strong_sim_cache, multi_strong),
                    (ease_sim_cache, multi_ease),
                    (sess_sim_cache, multi_sess),
                    (conv_sim_cache, multi_conv),
                ):
                    en = cache_m.get(ex_id)
                    if en is not None:
                        for cid_i, sc_v in zip(en[0].tolist(), en[1].tolist()):
                            dst_m[cid_i] = dst_m.get(cid_i, 0.0) + ew * sc_v

            rp3_keys = set(primary_rp3.keys()) | set(multi_rp3.keys()) | set(strong_p.keys()) | set(multi_strong.keys())
            rp3_scored = [
                (
                    primary_rp3.get(c, 0.0) + MULTI_KNN_WEIGHT * multi_rp3.get(c, 0.0)
                    + STRONG_SEL_WEIGHT * (strong_p.get(c, 0.0) + MULTI_KNN_WEIGHT * multi_strong.get(c, 0.0)),
                    c,
                )
                for c in rp3_keys if c != anc_id and c not in blocked
            ]
            rp3_scored.sort(key=lambda x: (-x[0], x[1]))
            rp3_rank_map = {c: rk for rk, (_, c) in enumerate(rp3_scored, 1)}

            ease_scored, ease_rank_map = _build_ranked(ease_p, multi_ease, anc_id, blocked)
            sess_scored, sess_rank_map = _build_ranked(sess_p, multi_sess, anc_id, blocked)
            conv_scored, conv_rank_map = _build_ranked(conv_p, multi_conv, anc_id, blocked)

            if len(ordered_cids) < k and (rp3_rank_map or ease_rank_map or sess_rank_map or conv_rank_map):
                rem_slots = k - len(ordered_cids)
                selected_graph = []
                selected_set = set()

                # Гарантированные квоты, чтобы Session, EASE^R и ConvGraph добавляли уникальных кандидатов
                for src_scored, quota in (
                    (rp3_scored, QUOTA_RP3),
                    (conv_scored, QUOTA_CONV),
                    (sess_scored, QUOTA_SESS),
                    (ease_scored, QUOTA_EASE),
                ):
                    if len(selected_graph) >= rem_slots:
                        break
                    added = 0
                    for _, cid_i in src_scored:
                        if cid_i in picked or cid_i in selected_set:
                            continue
                        selected_set.add(cid_i); selected_graph.append(cid_i)
                        added += 1
                        if len(selected_graph) >= rem_slots or added >= quota:
                            break

                def _rrf_loc_score(c):
                    r_rp3 = rp3_rank_map.get(c)
                    r_e = ease_rank_map.get(c)
                    r_s = sess_rank_map.get(c)
                    r_cv = conv_rank_map.get(c)
                    sc = (
                        (RRF_W_RP3 / (RRF_K + r_rp3) if r_rp3 is not None else 0.0)
                        + (RRF_W_EASE / (RRF_K + r_e) if r_e is not None else 0.0)
                        + (RRF_W_SESS / (RRF_K + r_s) if r_s is not None else 0.0)
                        + (RRF_W_CONV / (RRF_K + r_cv) if r_cv is not None else 0.0)
                    )
                    if anc_loc >= 0:
                        c_li = item_local_map.get(c)
                        if c_li is not None and int(item_loc_by_local[c_li]) == anc_loc:
                            sc *= (1.0 + LOC_BOOST)
                    return sc

                # Добивка оставшихся слотов сбалансированным RRF с учётом совпадения локации
                if len(selected_graph) < rem_slots:
                    union_keys = (
                        set(rp3_rank_map.keys()) | set(ease_rank_map.keys())
                        | set(sess_rank_map.keys()) | set(conv_rank_map.keys())
                    )
                    fused = [
                        (_rrf_loc_score(c), c)
                        for c in union_keys
                        if c not in picked and c not in selected_set
                    ]
                    fused.sort(key=lambda x: (-x[0], x[1]))
                    for _, cid_i in fused:
                        selected_set.add(cid_i); selected_graph.append(cid_i)
                        if len(selected_graph) >= rem_slots:
                            break

                # Пересортировываем всех отобранных графовых кандидатов по общему RRF + loc_boost,
                # чтобы stage1_rank и порядок в пуле оставались монотонными
                selected_graph.sort(key=lambda c: (-_rrf_loc_score(c), c))
                for cid_i in selected_graph:
                    picked.add(cid_i); ordered_cids.append(cid_i)

            if anc_loc >= 0 and anc_loc in pop_by_loc:
                _fill_fallback(ordered_cids, picked, pop_by_loc[anc_loc], anc_id, blocked, k, poploc_src, popfill_src)
            _fill_fallback(ordered_cids, picked, top_pop_global, anc_id, blocked, k, popfill_src)
            if anc_loc >= 0 and anc_loc in cold_by_loc:
                _fill_fallback(ordered_cids, picked, cold_by_loc[anc_loc], anc_id, blocked, k, poploc_src, popfill_src)
            _fill_fallback(ordered_cids, picked, cold_global, anc_id, blocked, k, popfill_src)

            ea_anc = ease_id_to_idx.get(anc_id) if ease_B is not None else None
            ex_ease_pairs = []
            if ease_B is not None and ex_anchors:
                for wi, ex_id in enumerate(ex_anchors):
                    ea_ex = ease_id_to_idx.get(ex_id)
                    if ea_ex is not None:
                        ex_ease_pairs.append((EXTRA_ANCHOR_WEIGHTS[wi], ea_ex))

            # Заранее собираем SVD-вектор якоря и взвешенный профиль юзера по доп. якорям
            svd_anc_vec = svd_V[anc_li] if (svd_V is not None and anc_li is not None) else None
            svd_user_vec = None
            if svd_V is not None:
                u_vec = np.zeros(svd_V.shape[1], dtype=np.float32)
                w_sum = 0.0
                if anc_li is not None:
                    u_vec += svd_V[anc_li]
                    w_sum += 1.0
                for wi, ex_id in enumerate(ex_anchors):
                    ex_li = item_local_map.get(ex_id)
                    if ex_li is not None:
                        ew = EXTRA_ANCHOR_WEIGHTS[wi]
                        u_vec += ew * svd_V[ex_li]
                        w_sum += ew
                if w_sum > 0.0:
                    unorm = float(np.linalg.norm(u_vec))
                    if unorm > 1e-8:
                        svd_user_vec = u_vec / unorm

            u_steps_map = user_item_step.get(uid, {})
            rel = targets_by_req.get(rid) if is_labeled else None
            for s1_pos, cid_i in enumerate(ordered_cids, 1):
                p_c = primary_cos.get(cid_i, 0.0)
                p_s = primary_shr.get(cid_i, 0.0)
                p_r = primary_rp3.get(cid_i, 0.0)
                m_c = multi_cos.get(cid_i, 0.0)
                m_r = multi_rp3.get(cid_i, 0.0)
                max_mr = max_multi_rp3.get(cid_i, 0.0)
                m_ht = multi_hits.get(cid_i, 0)
                sk_p = strong_p.get(cid_i, 0.0)
                sk_m = multi_strong.get(cid_i, 0.0)

                if cid_i in ease_p:
                    e_p = ease_p[cid_i]
                elif ea_anc is not None:
                    ec = ease_id_to_idx.get(cid_i)
                    e_p = float(ease_B[ea_anc, ec]) if ec is not None else 0.0
                else:
                    e_p = 0.0

                if cid_i in multi_ease:
                    e_m = multi_ease[cid_i]
                elif ex_ease_pairs:
                    ec = ease_id_to_idx.get(cid_i)
                    if ec is not None:
                        e_m = sum(ew * float(ease_B[ea_ex, ec]) for ew, ea_ex in ex_ease_pairs)
                    else:
                        e_m = 0.0
                else:
                    e_m = 0.0

                ss_p = sess_p.get(cid_i, 0.0)
                ss_m = multi_sess.get(cid_i, 0.0)
                ss_b = sess_bwd_p.get(cid_i, 0.0)
                cv_p = conv_p.get(cid_i, 0.0)
                cv_m = multi_conv.get(cid_i, 0.0)

                in_p = 1 if (cid_i in primary_rp3 or cid_i in strong_p) else 0
                in_m = 1 if (cid_i in multi_rp3 or cid_i in multi_strong) else 0

                if is_labeled:
                    out_buf["cutoff_us"].append(cutoff_val)
                    out_buf["target"].append(1 if cid_i in rel else 0)

                row_vals = {
                    "request_id": rid, "item_id": cid_i,
                    "knn_score": p_c, "knn_shrunk": p_s, "rp3_score": p_r,
                    "multi_knn_score": m_c, "multi_rp3_score": m_r, "max_multi_rp3_score": max_mr,
                    "multi_knn_hits": min(m_ht, 127), "strong_knn_score": sk_p, "strong_multi_knn_score": sk_m,
                    "ease_score": e_p, "multi_ease_score": e_m, "is_ease": 1 if cid_i in ease_rank_map else 0,
                    "sess_score": ss_p, "multi_sess_score": ss_m, "sess_bwd_score": ss_b,
                    "is_sess": 1 if cid_i in sess_rank_map else 0,
                    "conv_score": cv_p, "multi_conv_score": cv_m, "is_conv": 1 if cid_i in conv_rank_map else 0,
                    "is_knn": 1 if (in_p or in_m) else 0, "is_knn_primary": in_p,
                    "is_user_hist": 1 if cid_i in uhist_src else 0,
                    "is_pop_loc": 1 if cid_i in poploc_src else 0,
                    "is_pop_fill": 1 if cid_i in popfill_src else 0,
                    "stage1_rank": s1_pos,
                }

                st_u = uhist.get(cid_i)
                if st_u is not None:
                    row_vals.update({
                        "u_item_views": min(st_u[0], 32000), "u_item_favs": min(st_u[1], 32000),
                        "u_item_last_view_age_h": st_u[2] / 3600.0 if st_u[2] < inf_val else float("nan"),
                        "u_item_last_fav_age_h": st_u[3] / 3600.0 if st_u[3] < inf_val else float("nan"),
                        "u_item_last_age_h": st_u[4] / 3600.0 if st_u[4] < inf_val else float("nan"),
                        "u_item_first_age_h": st_u[5] / 3600.0 if st_u[5] < inf_val else float("nan"),
                        "u_item_n_sessions": min(st_u[6], 32000),
                        "u_item_views_after_fav": min(st_u[8], 32000),
                        "u_item_step_from_end": min(u_steps_map.get(cid_i, 0), 32000),
                    })
                else:
                    row_vals.update({
                        "u_item_views": 0, "u_item_favs": 0,
                        "u_item_last_view_age_h": float("nan"), "u_item_last_fav_age_h": float("nan"),
                        "u_item_last_age_h": float("nan"), "u_item_first_age_h": float("nan"),
                        "u_item_n_sessions": 0, "u_item_views_after_fav": 0, "u_item_step_from_end": 0,
                    })

                li = item_local_map.get(cid_i)
                if li is not None and item_stats is not None:
                    row_st = item_stats[li]
                    for si, sname in enumerate(STAT_NAMES):
                        row_vals[sname] = float(row_st[si])
                    row_vals.update({
                        "item_last_age_h": float(item_last_age_h[li]),
                        "item_first_age_h": float(item_first_age_h[li]),
                        "item_last_msg_age_h": float(item_last_msg_age_h[li]),
                        "smart_pop": float(smart_pop[li]),
                        "knn_item_deg": int(item_deg_knn[li]),
                        "knn_item_strong_deg": int(item_deg_strong[li]),
                    })
                    c_loc = int(item_loc_by_local[li])
                    if svd_V is not None:
                        c_vec = svd_V[li]
                        row_vals["svd_anc_cos"] = float(np.dot(svd_anc_vec, c_vec)) if svd_anc_vec is not None else 0.0
                        row_vals["svd_user_cos"] = float(np.dot(svd_user_vec, c_vec)) if svd_user_vec is not None else 0.0
                    else:
                        row_vals["svd_anc_cos"] = row_vals["svd_user_cos"] = 0.0
                else:
                    for sname in STAT_NAMES:
                        row_vals[sname] = 0.0
                    row_vals.update({
                        "item_last_age_h": float("nan"), "item_first_age_h": float("nan"),
                        "item_last_msg_age_h": float("nan"), "smart_pop": 0.0,
                        "knn_item_deg": 0, "knn_item_strong_deg": 0,
                        "svd_anc_cos": 0.0, "svd_user_cos": 0.0,
                    })
                    c_loc = cold_loc_map.get(cid_i, -1)

                row_vals["same_location"] = 1 if (anc_loc >= 0 and c_loc == anc_loc) else 0
                for col_k, col_v in row_vals.items():
                    out_buf[col_k].append(col_v)

            if is_labeled and rel:
                n_rel = len(rel)
                rp3_set = set(rp3_rank_map.keys())
                ease_set = set(ease_rank_map.keys())
                sess_set = set(sess_rank_map.keys())
                rec_uhist += len(uhist_src & rel) / n_rel
                rec_rp3_pm += len((rp3_set & picked) & rel) / n_rel
                rec_ease += len((ease_set & picked) & rel) / n_rel
                rec_sess += len((sess_set & picked) & rel) / n_rel
                rec_all_g += len(((rp3_set | ease_set | sess_set | uhist_src) & picked) & rel) / n_rel
                rec_total += len(picked & rel) / n_rel
                n_eval += 1

        if out_buf["request_id"]:
            cols_dict = {field.name: pa.array(out_buf[field.name], type=field.type) for field in schema}
            writer.write_table(pa.table(cols_dict, schema=schema))
            written_rows += len(out_buf["request_id"])

        del mat_csr, mat_T_csr, s_mat_csr, s_mat_T_csr, anchor_sim_cache, strong_sim_cache
        del ease_sim_cache, ease_B, ease_id_to_idx, sess_sim_cache, sess_bwd_cache, conv_sim_cache, svd_V
        del item_stats, user_item_hist, user_item_step
        if gi % 100 == 0 or gi == n_groups:
            print(f"    [{label}] [{gi}/{n_groups}] групп | строк в окне: {written_rows:,}", flush=True)

    if is_labeled and n_eval > 0:
        print(
            f"  [{label}] Recall@{k} | user_hist: {rec_uhist / n_eval:.4f} | "
            f"RP3 p+multi: {rec_rp3_pm / n_eval:.4f} | EASE^R: {rec_ease / n_eval:.4f} | "
            f"Session: {rec_sess / n_eval:.4f} | ALL_graphs+uhist: {rec_all_g / n_eval:.4f} | "
            f"ALL (+smart pop): {rec_total / n_eval:.4f} (запросов: {n_eval:,})",
            flush=True,
        )

    meta_df = pd.DataFrame(req_meta_rows)
    return written_rows, meta_df, future_df




def run_stage1_train(cat_item_ids, cat_group_ids, cat_loc_ids, max_time):
    """Прогоняет Stage 1 по всем окнам из TRAIN_SHIFTS и сохраняет train_candidates/requests/targets.parquet."""
    print("\n--- 1. Офлайн-генерация пула (user_hist + RP3beta + EASE^R + Session + smart_pop) ---", flush=True)
    all_req_meta = []
    all_tgt = []
    total_rows = 0

    with pq.ParquetWriter("train_candidates.parquet", CAND_SCHEMA_TRAIN, compression="zstd") as writer:
        for shift in TRAIN_SHIFTS:
            cutoff = max_time - shift * DAY_US
            future_end = cutoff + DAY_US
            tag = f"tr_s{shift}"
            print(
                f"\nОкно shift={shift} сут.: req=({cutoff - REQ_WIN_US}, {cutoff}], tgt=({cutoff}, {future_end}]",
                flush=True,
            )
            w_req, w_future = build_window_requests_and_future(
                history_path=HISTORY_PATH,
                cat_item_ids=cat_item_ids,
                cat_group_ids=cat_group_ids,
                cutoff=cutoff,
                future_end=future_end,
                pq_batch_size=PQ_BATCH_SIZE,
                tag=tag,
            )
            print(
                f"  [{tag}] предварительных запросов: {len(w_req):,} "
                f"(уник. юзеров: {w_req['user_id'].nunique() if not w_req.empty else 0:,})",
                flush=True,
            )
            if w_req.empty:
                continue

            written, clean_meta, clean_tgt = build_candidates_for_window(
                req_df=w_req,
                history_path=HISTORY_PATH,
                cat_item_ids=cat_item_ids,
                cat_group_ids=cat_group_ids,
                cat_loc_ids=cat_loc_ids,
                writer=writer,
                schema=CAND_SCHEMA_TRAIN,
                ref_time=cutoff,
                k=K_CANDIDATES,
                cutoff=cutoff,
                future_df=w_future,
                label=tag,
            )
            total_rows += written
            if not clean_meta.empty:
                all_req_meta.append(clean_meta)
                all_tgt.append(clean_tgt)
            del w_req, w_future, clean_meta, clean_tgt
            gc.collect()

    if all_req_meta:
        pd.concat(all_req_meta, ignore_index=True).to_parquet("train_requests.parquet", index=False)
        pd.concat(all_tgt, ignore_index=True).to_parquet("train_targets.parquet", index=False)
    print(f"\nСохранено: train_candidates.parquet ({total_rows:,} строк)", flush=True)


def main():
    """Точка входа для автономного запуска Stage 1 (генерация обучающих и валидационных кандидатов)."""
    cat_item_ids, cat_group_ids, cat_loc_ids = load_catalog_lookup(CATALOG_PATH)
    print(f"Каталог загружен: {len(cat_item_ids):,} активных объявлений", flush=True)
    max_time = get_max_history_time(HISTORY_PATH, PQ_BATCH_SIZE)
    print(
        f"max_time={max_time} | shifts={TRAIN_SHIFTS} | k={K_CANDIDATES} | "
        f"extra_anchors={MAX_EXTRA_ANCHORS} | EASE(M<={EASE_MAX_ITEMS}, lam={EASE_LAMBDA_MIN}..{EASE_LAMBDA_MAX}) | "
        f"Session(win={SESSION_WIN_S // 3600}ч, lag={SESSION_LOOKBACK}) | "
        f"Quotas(RP3={QUOTA_RP3}, Sess={QUOTA_SESS}, EASE={QUOTA_EASE})",
        flush=True,
    )
    run_stage1_train(cat_item_ids, cat_group_ids, cat_loc_ids, max_time)


if __name__ == "__main__":
    main()
