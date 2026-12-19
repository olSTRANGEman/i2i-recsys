import gc
import math
import os
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import csc_matrix
from catboost import CatBoostRanker, Pool

from online_pipeline import FEATURE_COLS, add_features, compute_ranking_metrics

# ==================== КОНФИГ (HARDCODE) ====================
RUN_STAGE1 = True             # False — пропустить генерацию кандидатов и сразу учить бустинг
RUN_TRAIN = True              # Обучить CatBoostRanker (YetiRank, GPU) и замерить Val NDCG@10
BUILD_PROD_SNAPSHOT = False   # True — только когда готов собирать суточный снимок по requests.parquet
RETRAIN_FULL_FOR_PROD = False # True — дообучить финальную модель на всех окнах перед сохранением

TRAIN_SHIFTS = [1, 2, 3, 4]      # shift=1 идёт в валидацию, остальные — в train (для лучшего скора можно [1, 2, 3, 4])
K_CANDIDATES = 100
SEED = 42

CATALOG_PATH = "catalog.parquet"
HISTORY_PATH = "history.parquet"
REQUESTS_PATH = "requests.parquet"
MODEL_PATH = "catboost_ranker.cbm"

# Параметры Stage 1 (RP3beta + strong fav/msg + multi-anchor + user_hist)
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

MAX_EXTRA_ANCHORS = 5
EXTRA_ANCHOR_WEIGHTS = (0.65, 0.45, 0.30, 0.20, 0.15)
MULTI_KNN_WEIGHT = 0.6
STRONG_SEL_WEIGHT = 0.15
LOC_BOOST = 0.35
PER_ANCHOR_TOP = 150

# Параметры CatBoostRanker (YetiRank, GPU)
CB_ITERATIONS = 1000
CB_LR = 0.05
CB_DEPTH = 6
CB_L2_REG = 5.0
CB_METRIC_PERIOD = 20
CB_EARLY_STOPPING = 100
# ===========================================================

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
    ("multi_knn_hits", pa.int8()),
    ("strong_knn_score", pa.float32()),
    ("strong_multi_knn_score", pa.float32()),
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
    ("smart_pop", pa.float32()),
]

CAND_SCHEMA_TRAIN = pa.schema([("cutoff_us", pa.int64())] + BASE_CAND_FIELDS + [("target", pa.int8())])
CAND_SCHEMA_PROD = pa.schema(BASE_CAND_FIELDS)


def load_catalog_lookup(catalog_path):
    """Загружает каталог и строит компактные массивы item_id, group_id, location_id."""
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
    pos = np.searchsorted(cat_item_ids, item_ids)
    valid = pos < len(cat_item_ids)
    valid[valid] &= cat_item_ids[pos[valid]] == item_ids[valid]
    return pos, valid


def encode_event_weights(et_col):
    w = np.zeros(len(et_col), dtype=np.int8)
    for name, weight in EVENT_WEIGHTS.items():
        mask = pc.equal(et_col, name).to_numpy(zero_copy_only=False)
        if mask.any():
            w[mask] = weight
    return w


def get_max_history_time(history_path, pq_batch_size):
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
    """Запросы из (cutoff - 6ч, cutoff] с дедупликацией по (user_id, anchor_item_id) и ответы из (cutoff, future_end]."""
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


def dedup_group_interactions(u_raw, pos_raw, w_raw, age_raw):
    u_codes, u_uniques = pd.factorize(u_raw, sort=False)
    it_codes, it_uniques = pd.factorize(pos_raw, sort=False)
    n_u = len(u_uniques)
    n_i = len(it_uniques)

    decay = np.exp(-age_raw.astype(np.float32) / np.float32(DECAY_TAU_S)).astype(np.float32)
    w_dec = (w_raw.astype(np.float32) * decay).astype(np.float32)

    keys = u_codes.astype(np.int64) * n_i + it_codes.astype(np.int64)
    order = np.argsort(keys)
    keys_sorted = keys[order]

    first = np.empty(len(keys_sorted), dtype=bool)
    first[0] = True
    first[1:] = keys_sorted[1:] != keys_sorted[:-1]
    starts = np.flatnonzero(first)

    rep = order[starts]
    max_w_dec = np.maximum.reduceat(w_dec[order], starts)
    u_dedup = u_codes[rep].astype(np.int32, copy=False)
    it_dedup = it_codes[rep].astype(np.int32, copy=False)
    user_deg = np.bincount(u_dedup, minlength=n_u)

    strong_mask = w_raw >= W_FAV
    if strong_mask.any():
        keys_s = keys[strong_mask]
        ord_s = np.argsort(keys_s)
        ks_sorted = keys_s[ord_s]
        first_s = np.empty(len(ks_sorted), dtype=bool)
        first_s[0] = True
        first_s[1:] = ks_sorted[1:] != ks_sorted[:-1]
        starts_s = np.flatnonzero(first_s)
        rep_s = ord_s[starts_s]
        u_s_dedup = u_codes[strong_mask][rep_s].astype(np.int32, copy=False)
        it_s_dedup = it_codes[strong_mask][rep_s].astype(np.int32, copy=False)
        w_s_dec = np.maximum.reduceat(w_dec[strong_mask][ord_s], starts_s)
    else:
        u_s_dedup = np.empty(0, dtype=np.int32)
        it_s_dedup = np.empty(0, dtype=np.int32)
        w_s_dec = np.empty(0, dtype=np.float32)

    return (
        u_codes, it_codes,
        u_dedup, it_dedup, max_w_dec,
        u_s_dedup, it_s_dedup, w_s_dec,
        user_deg, u_uniques, it_uniques,
    )


def compute_item_window_stats(it_codes, w_raw, age_raw, u_codes, user_deg, max_user_items, n_i):
    stats = np.zeros((n_i, 12), dtype=np.float32)
    last_age_s = np.full(n_i, INF_AGE_S, dtype=np.int32)

    nb = user_deg[u_codes] <= max_user_items
    if nb.any():
        it_nb = it_codes[nb]
        w_nb = w_raw[nb]
        age_nb = age_raw[nb]
        np.minimum.at(last_age_s, it_nb, age_nb)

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

    pop_24h = stats[:, 3] * W_VIEW + stats[:, 4] * W_FAV + stats[:, 5] * W_MSG
    pop_3d = stats[:, 6] * W_VIEW + stats[:, 7] * W_FAV + stats[:, 8] * W_MSG
    pop_28d = stats[:, 9] * W_VIEW + stats[:, 10] * W_FAV + stats[:, 11] * W_MSG
    smart_pop = (pop_24h + 0.5 * pop_3d).astype(np.float32)
    return stats, item_last_age_h, smart_pop, pop_28d


def build_group_csr_with_stats(u_dedup, it_dedup, max_w_dec, full_user_deg, n_i, max_user_items):
    empty_norm = np.zeros(n_i, dtype=np.float32)
    empty_deg = np.zeros(n_i, dtype=np.int32)
    if len(u_dedup) == 0:
        return None, None, empty_norm, empty_deg

    local_deg = np.bincount(u_dedup, minlength=len(full_user_deg))
    keep = (local_deg[u_dedup] >= 2) & (full_user_deg[u_dedup] <= max_user_items)
    if not keep.any():
        return None, None, empty_norm, empty_deg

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
    cache = {}
    if mat_csr is None or not anc_ids:
        return cache

    valid = [a for a in anc_ids if item_norm[item_local_map[a]] > 0.0]
    if not valid:
        return cache

    shrink_f = np.float32(SHRINK_DEG)
    rp3_alpha = np.float32(RP3_ALPHA)
    rp3_beta = np.float32(RP3_BETA)

    deg_f = item_deg.astype(np.float32)
    shr_item = np.sqrt(deg_f / (deg_f + shrink_f)).astype(np.float32)
    rp3_denom_c = np.power(deg_f + shrink_f, rp3_beta).astype(np.float32)

    for start in range(0, len(valid), batch_size):
        b_anc = valid[start : start + batch_size]
        b_idx = np.array([item_local_map[a] for a in b_anc], dtype=np.int32)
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
    rec_uhist = rec_knn_p = rec_knn_pm = rec_strong = rec_knn_uh = rec_total = 0.0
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
        smart_pop = None
        item_deg_knn = None
        item_deg_strong = None
        top_pop_global = np.empty(0, dtype=np.int64)
        pop_by_loc = {}
        mat_csr = mat_T_csr = None
        item_norm = None
        s_mat_csr = s_mat_T_csr = None
        s_item_norm = None

        sl = group_slices.get(g_id)
        if sl is not None:
            s, e = sl
            u_raw = h_user[s:e]
            pos_raw = h_pos[s:e]
            w_raw = h_w[s:e]
            age_raw = h_age[s:e]

            req_ev_mask = np.isin(u_raw, unique_req_uids)
            if req_ev_mask.any():
                ru_l = u_raw[req_ev_mask].tolist()
                rit_l = cat_item_ids[pos_raw[req_ev_mask]].tolist()
                rw_l = w_raw[req_ev_mask].tolist()
                ra_l = age_raw[req_ev_mask].tolist()
                for uid, cid_i, w_i, a_i in zip(ru_l, rit_l, rw_l, ra_l):
                    if w_i == W_MSG:
                        user_messaged.setdefault(uid, set()).add(cid_i)
                    u_dict = user_item_hist.get(uid)
                    if u_dict is None:
                        u_dict = {}
                        user_item_hist[uid] = u_dict
                    st = u_dict.get(cid_i)
                    if st is None:
                        st = [0, 0, inf_val, inf_val, a_i]
                        u_dict[cid_i] = st
                    elif a_i < st[4]:
                        st[4] = a_i
                    if w_i == W_VIEW:
                        st[0] += 1
                        if a_i < st[2]:
                            st[2] = a_i
                    elif w_i == W_FAV:
                        st[1] += 1
                        if a_i < st[3]:
                            st[3] = a_i

            (
                u_codes, it_codes,
                u_dedup, it_dedup, max_w_dec,
                u_s_dedup, it_s_dedup, w_s_dec,
                user_deg, u_uniques, it_uniques,
            ) = dedup_group_interactions(u_raw, pos_raw, w_raw, age_raw)

            n_i = len(it_uniques)
            item_id_by_local = cat_item_ids[it_uniques]
            item_loc_by_local = cat_loc_ids[it_uniques]
            item_local_map = {int(it_id): i for i, it_id in enumerate(item_id_by_local)}

            u_deg_mask = np.isin(u_uniques, unique_req_uids)
            if u_deg_mask.any():
                u_deg_map = dict(zip(u_uniques[u_deg_mask].tolist(), user_deg[u_deg_mask].tolist()))

            item_stats, item_last_age_h, smart_pop, pop_28d = compute_item_window_stats(
                it_codes, w_raw, age_raw, u_codes, user_deg, max_user_items, n_i
            )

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

        anchor_list = list(unique_needed_anchors)
        anchor_sim_cache = query_anchor_cache(
            anchor_list, mat_csr, mat_T_csr, item_norm, item_deg_knn,
            item_id_by_local, item_local_map, batch_size, PER_ANCHOR_TOP, compute_extra=True,
        )
        strong_sim_cache = query_anchor_cache(
            anchor_list, s_mat_csr, s_mat_T_csr, s_item_norm, item_deg_strong,
            item_id_by_local, item_local_map, batch_size, PER_ANCHOR_TOP, compute_extra=False,
        )

        out_cut = []
        out_rid, out_iid = [], []
        out_knn, out_shr, out_rp3 = [], [], []
        out_mknn, out_mrp3, out_mhits = [], [], []
        out_sknn, out_smknn = [], []
        out_deg, out_sdeg = [], []
        out_isknn, out_isknnp, out_isuh, out_ispoploc, out_ispopfill = [], [], [], [], []
        out_sameloc = []
        out_uv, out_uf, out_ulv, out_ulf, out_ula = [], [], [], [], []
        out_stats = [[] for _ in range(12)]
        out_last_age_h, out_spop = [], []
        out_tgt = []

        for r_idx in range(len(req_ids)):
            rid = req_ids[r_idx]
            uid = int(req_uids[r_idx])
            anc_id = int(req_anchors[r_idx])
            anc_loc = int(req_anc_locs[r_idx])
            blocked = user_messaged.get(uid, ())
            uhist = user_item_hist.get(uid, {})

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
            meta = {
                "request_id": rid,
                "user_id": uid,
                "anchor_item_id": anc_id,
                "anchor_hour": anc_hour,
                "u_group_items": int(u_deg_map.get(uid, 0)),
                "u_group_msgs": int(len(blocked)),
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
                    picked.add(cid_i)
                    uhist_src.add(cid_i)
                    ordered_cids.append(cid_i)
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
                        picked.add(cid_i)
                        uhist_src.add(cid_i)
                        ordered_cids.append(cid_i)
                        if len(ordered_cids) >= uh_limit:
                            break

            primary_cos = {}
            primary_shr = {}
            primary_rp3 = {}
            p_entry = anchor_sim_cache.get(anc_id)
            if p_entry is not None:
                p_ids, p_cos, p_shr, p_rp3 = p_entry
                p_ids_l = p_ids.tolist()
                primary_cos = dict(zip(p_ids_l, p_cos.tolist()))
                primary_shr = dict(zip(p_ids_l, p_shr.tolist()))
                primary_rp3 = dict(zip(p_ids_l, p_rp3.tolist()))

            strong_p = {}
            sp_entry = strong_sim_cache.get(anc_id)
            if sp_entry is not None:
                strong_p = dict(zip(sp_entry[0].tolist(), sp_entry[1].tolist()))

            multi_cos = {}
            multi_rp3 = {}
            multi_hits = {}
            multi_strong = {}
            for wi, ex_id in enumerate(req_extra_anchors[r_idx]):
                ew = EXTRA_ANCHOR_WEIGHTS[wi]
                ex_entry = anchor_sim_cache.get(ex_id)
                if ex_entry is not None:
                    ex_ids, ex_cos, _, ex_rp3 = ex_entry
                    for cid_i, c_sc, r_sc in zip(ex_ids.tolist(), ex_cos.tolist(), ex_rp3.tolist()):
                        multi_cos[cid_i] = multi_cos.get(cid_i, 0.0) + ew * c_sc
                        multi_rp3[cid_i] = multi_rp3.get(cid_i, 0.0) + ew * r_sc
                        multi_hits[cid_i] = multi_hits.get(cid_i, 0) + 1
                sex_entry = strong_sim_cache.get(ex_id)
                if sex_entry is not None:
                    for cid_i, r_sc in zip(sex_entry[0].tolist(), sex_entry[1].tolist()):
                        multi_strong[cid_i] = multi_strong.get(cid_i, 0.0) + ew * r_sc

            if len(ordered_cids) < k and (primary_rp3 or multi_rp3 or strong_p or multi_strong):
                all_k_keys = (
                    set(primary_rp3.keys())
                    | set(multi_rp3.keys())
                    | set(strong_p.keys())
                    | set(multi_strong.keys())
                )
                scored_k = []
                for c in all_k_keys:
                    if c == anc_id or c in blocked or c in picked:
                        continue
                    base_sel = (
                        primary_rp3.get(c, 0.0)
                        + MULTI_KNN_WEIGHT * multi_rp3.get(c, 0.0)
                        + STRONG_SEL_WEIGHT * (strong_p.get(c, 0.0) + MULTI_KNN_WEIGHT * multi_strong.get(c, 0.0))
                    )
                    if anc_loc >= 0:
                        c_li = item_local_map.get(c)
                        if c_li is not None and int(item_loc_by_local[c_li]) == anc_loc:
                            base_sel *= (1.0 + LOC_BOOST)
                    scored_k.append((base_sel, c))
                scored_k.sort(key=lambda x: x[0], reverse=True)
                for _, cid_i in scored_k:
                    picked.add(cid_i)
                    ordered_cids.append(cid_i)
                    if len(ordered_cids) >= k:
                        break

            if len(ordered_cids) < k and anc_loc >= 0 and anc_loc in pop_by_loc:
                for cid in pop_by_loc[anc_loc]:
                    cid_i = int(cid)
                    if cid_i == anc_id or cid_i in blocked or cid_i in picked:
                        continue
                    picked.add(cid_i); poploc_src.add(cid_i); popfill_src.add(cid_i); ordered_cids.append(cid_i)
                    if len(ordered_cids) >= k:
                        break

            if len(ordered_cids) < k and len(top_pop_global):
                for cid in top_pop_global:
                    cid_i = int(cid)
                    if cid_i == anc_id or cid_i in blocked or cid_i in picked:
                        continue
                    picked.add(cid_i); popfill_src.add(cid_i); ordered_cids.append(cid_i)
                    if len(ordered_cids) >= k:
                        break

            if len(ordered_cids) < k and anc_loc >= 0 and anc_loc in cold_by_loc:
                for cid in cold_by_loc[anc_loc]:
                    cid_i = int(cid)
                    if cid_i == anc_id or cid_i in blocked or cid_i in picked:
                        continue
                    picked.add(cid_i); poploc_src.add(cid_i); popfill_src.add(cid_i); ordered_cids.append(cid_i)
                    if len(ordered_cids) >= k:
                        break

            if len(ordered_cids) < k and len(cold_global):
                for cid in cold_global:
                    cid_i = int(cid)
                    if cid_i == anc_id or cid_i in blocked or cid_i in picked:
                        continue
                    picked.add(cid_i); popfill_src.add(cid_i); ordered_cids.append(cid_i)
                    if len(ordered_cids) >= k:
                        break

            rel = targets_by_req.get(rid) if is_labeled else None
            for cid_i in ordered_cids:
                p_c = primary_cos.get(cid_i, 0.0)
                p_s = primary_shr.get(cid_i, 0.0)
                p_r = primary_rp3.get(cid_i, 0.0)
                m_c = multi_cos.get(cid_i, 0.0)
                m_r = multi_rp3.get(cid_i, 0.0)
                m_ht = multi_hits.get(cid_i, 0)
                sk_p = strong_p.get(cid_i, 0.0)
                sk_m = multi_strong.get(cid_i, 0.0)

                in_p = 1 if (cid_i in primary_rp3 or cid_i in strong_p) else 0
                in_m = 1 if (cid_i in multi_rp3 or cid_i in multi_strong) else 0

                if is_labeled:
                    out_cut.append(cutoff_val)
                    out_tgt.append(1 if cid_i in rel else 0)
                out_rid.append(rid)
                out_iid.append(cid_i)
                out_knn.append(p_c)
                out_shr.append(p_s)
                out_rp3.append(p_r)
                out_mknn.append(m_c)
                out_mrp3.append(m_r)
                out_mhits.append(min(m_ht, 127))
                out_sknn.append(sk_p)
                out_smknn.append(sk_m)
                out_isknn.append(1 if (in_p or in_m) else 0)
                out_isknnp.append(in_p)
                out_isuh.append(1 if cid_i in uhist_src else 0)
                out_ispoploc.append(1 if cid_i in poploc_src else 0)
                out_ispopfill.append(1 if cid_i in popfill_src else 0)

                st_u = uhist.get(cid_i)
                if st_u is not None:
                    out_uv.append(min(st_u[0], 32000))
                    out_uf.append(min(st_u[1], 32000))
                    out_ulv.append(st_u[2] / 3600.0 if st_u[2] < inf_val else float("nan"))
                    out_ulf.append(st_u[3] / 3600.0 if st_u[3] < inf_val else float("nan"))
                    out_ula.append(st_u[4] / 3600.0 if st_u[4] < inf_val else float("nan"))
                else:
                    out_uv.append(0); out_uf.append(0)
                    out_ulv.append(float("nan")); out_ulf.append(float("nan")); out_ula.append(float("nan"))

                li = item_local_map.get(cid_i)
                if li is not None and item_stats is not None:
                    row_st = item_stats[li]
                    for si in range(12):
                        out_stats[si].append(float(row_st[si]))
                    out_last_age_h.append(float(item_last_age_h[li]))
                    out_spop.append(float(smart_pop[li]))
                    out_deg.append(int(item_deg_knn[li]))
                    out_sdeg.append(int(item_deg_strong[li]))
                    c_loc = int(item_loc_by_local[li])
                else:
                    for si in range(12):
                        out_stats[si].append(0.0)
                    out_last_age_h.append(float("nan"))
                    out_spop.append(0.0)
                    out_deg.append(0); out_sdeg.append(0)
                    c_loc = cold_loc_map.get(cid_i, -1)

                out_sameloc.append(1 if (anc_loc >= 0 and c_loc == anc_loc) else 0)

            if is_labeled and rel:
                n_rel = len(rel)
                p_set = set(primary_rp3.keys())
                pm_set = p_set | set(multi_rp3.keys())
                s_set = set(strong_p.keys()) | set(multi_strong.keys())
                all_k_set = pm_set | s_set
                rec_uhist += len(uhist_src & rel) / n_rel
                rec_knn_p += len((p_set & picked) & rel) / n_rel
                rec_knn_pm += len((pm_set & picked) & rel) / n_rel
                rec_strong += len((s_set & picked) & rel) / n_rel
                rec_knn_uh += len(((all_k_set | uhist_src) & picked) & rel) / n_rel
                rec_total += len(picked & rel) / n_rel
                n_eval += 1

        if out_rid:
            cols_dict = {
                "request_id": pa.array(out_rid, type=pa.string()),
                "item_id": pa.array(out_iid, type=pa.int64()),
                "knn_score": pa.array(out_knn, type=pa.float32()),
                "knn_shrunk": pa.array(out_shr, type=pa.float32()),
                "rp3_score": pa.array(out_rp3, type=pa.float32()),
                "multi_knn_score": pa.array(out_mknn, type=pa.float32()),
                "multi_rp3_score": pa.array(out_mrp3, type=pa.float32()),
                "multi_knn_hits": pa.array(out_mhits, type=pa.int8()),
                "strong_knn_score": pa.array(out_sknn, type=pa.float32()),
                "strong_multi_knn_score": pa.array(out_smknn, type=pa.float32()),
                "knn_item_deg": pa.array(out_deg, type=pa.int32()),
                "knn_item_strong_deg": pa.array(out_sdeg, type=pa.int32()),
                "is_knn": pa.array(out_isknn, type=pa.int8()),
                "is_knn_primary": pa.array(out_isknnp, type=pa.int8()),
                "is_user_hist": pa.array(out_isuh, type=pa.int8()),
                "is_pop_loc": pa.array(out_ispoploc, type=pa.int8()),
                "is_pop_fill": pa.array(out_ispopfill, type=pa.int8()),
                "same_location": pa.array(out_sameloc, type=pa.int8()),
                "u_item_views": pa.array(out_uv, type=pa.int16()),
                "u_item_favs": pa.array(out_uf, type=pa.int16()),
                "u_item_last_view_age_h": pa.array(out_ulv, type=pa.float32()),
                "u_item_last_fav_age_h": pa.array(out_ulf, type=pa.float32()),
                "u_item_last_age_h": pa.array(out_ula, type=pa.float32()),
                "item_last_age_h": pa.array(out_last_age_h, type=pa.float32()),
                "smart_pop": pa.array(out_spop, type=pa.float32()),
            }
            for si, sname in enumerate(STAT_NAMES):
                cols_dict[sname] = pa.array(out_stats[si], type=pa.float32())
            if is_labeled:
                cols_dict["cutoff_us"] = pa.array(out_cut, type=pa.int64())
                cols_dict["target"] = pa.array(out_tgt, type=pa.int8())
            writer.write_table(pa.table(cols_dict, schema=schema))
            written_rows += len(out_rid)

        del mat_csr, mat_T_csr, s_mat_csr, s_mat_T_csr, anchor_sim_cache, strong_sim_cache, item_stats, user_item_hist
        if gi % 100 == 0 or gi == n_groups:
            print(f"    [{label}] [{gi}/{n_groups}] групп | строк в окне: {written_rows:,}", flush=True)

    if is_labeled and n_eval > 0:
        print(
            f"  [{label}] Recall@{k} | user_hist: {rec_uhist / n_eval:.4f} | "
            f"RP3 primary: {rec_knn_p / n_eval:.4f} | RP3 p+multi: {rec_knn_pm / n_eval:.4f} | "
            f"strong(fav/msg): {rec_strong / n_eval:.4f} | all_kNN+uhist: {rec_knn_uh / n_eval:.4f} | "
            f"ALL (+smart pop): {rec_total / n_eval:.4f} (запросов: {n_eval:,})",
            flush=True,
        )

    meta_df = pd.DataFrame(req_meta_rows)
    return written_rows, meta_df, future_df


def run_stage1_train(cat_item_ids, cat_group_ids, cat_loc_ids, max_time):
    print("\n--- 1. Офлайн-генерация обучающего пула (окно 6ч) ---", flush=True)
    all_req_meta = []
    all_tgt = []
    total_rows = 0

    with pq.ParquetWriter("train_candidates.parquet", CAND_SCHEMA_TRAIN, compression="zstd") as writer:
        for shift in TRAIN_SHIFTS:
            cutoff = max_time - shift * DAY_US
            future_end = cutoff + DAY_US
            tag = f"tr_s{shift}"
            print(f"\nОкно shift={shift} сут.: req=({cutoff - REQ_WIN_US}, {cutoff}], tgt=({cutoff}, {future_end}]", flush=True)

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

def _load_window_xyg(cands_path, reqs_meta, cutoff_val, pos_only=True):
    """Загружает одно окно cutoff_us, считает фичи и сразу возвращает компактные numpy-массивы."""
    df = pd.read_parquet(cands_path, filters=[("cutoff_us", "==", cutoff_val)])
    if df.empty:
        return None, None, None, None, None

    if pos_only:
        has_pos = df.groupby("request_id", sort=False)["target"].transform("sum").to_numpy() > 0
        df = df.loc[has_pos].reset_index(drop=True)
        if df.empty:
            return None, None, None, None, None

    rids_needed = set(df["request_id"].astype(str).unique())
    meta_sub = reqs_meta[reqs_meta["request_id"].isin(rids_needed)]

    df = add_features(df, meta_sub)
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32, copy=True)
    y = df["target"].to_numpy(dtype=np.float32, copy=True)
    rids = df["request_id"].to_numpy(copy=True)
    items = df["item_id"].to_numpy(dtype=np.int64, copy=True)

    # Компактный int32 group_id вместо массива Python-строк
    gids, _ = pd.factorize(rids, sort=False)
    gids = gids.astype(np.int32, copy=False)

    del df, meta_sub
    gc.collect()
    return X, y, gids, rids, items


def _predict_in_chunks(model, X, chunk_size=500_000):
    """Предсказание батчами без создания тяжелого CatBoost Pool на весь val."""
    n = len(X)
    preds = np.empty(n, dtype=np.float32)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        preds[s:e] = np.asarray(model.predict(X[s:e]), dtype=np.float32)
    return preds


def run_train_catboost():
    print("\n--- 2. Обучение CatBoostRanker (YetiRank, GPU, экономный по RAM режим) ---", flush=True)
    reqs_meta = pd.read_parquet("train_requests.parquet")
    reqs_meta["request_id"] = reqs_meta["request_id"].astype(str)

    cutoff_col = pd.read_parquet("train_candidates.parquet", columns=["cutoff_us"])["cutoff_us"]
    cutoffs = sorted(int(c) for c in cutoff_col.unique())
    del cutoff_col
    gc.collect()

    if len(cutoffs) < 2:
        raise ValueError("Для временного сплита нужно минимум 2 окна cutoff_us в train_candidates.parquet")

    val_cutoff = cutoffs[-1]
    train_cutoffs = cutoffs[:-1]
    print(f"Сплит по времени: train ({len(train_cutoffs)} окон), val (cutoff_us={val_cutoff})")

    # 1. Загружаем train-окна по одному, сразу фильтруя пустые запросы
    X_tr_parts, y_tr_parts, g_tr_parts = [], [], []
    gid_offset = 0
    for c_val in train_cutoffs:
        X_c, y_c, g_c, _, _ = _load_window_xyg("train_candidates.parquet", reqs_meta, c_val, pos_only=True)
        if X_c is None:
            continue
        g_c = g_c + np.int32(gid_offset)
        gid_offset = int(g_c.max()) + 1
        X_tr_parts.append(X_c)
        y_tr_parts.append(y_c)
        g_tr_parts.append(g_c)
        print(f"  train окно {c_val}: {len(X_c):,} строк, позитивов: {int(y_c.sum()):,}", flush=True)

    X_train = np.concatenate(X_tr_parts, axis=0); del X_tr_parts
    y_train = np.concatenate(y_tr_parts, axis=0); del y_tr_parts
    g_train = np.concatenate(g_tr_parts, axis=0); del g_tr_parts
    gc.collect()

    print(
        f"Train с позитивом: {len(X_train):,} строк ({gid_offset:,} запросов), "
        f"позитивов: {int(y_train.sum()):,}"
    )

    train_pool = Pool(data=X_train, label=y_train, group_id=g_train, feature_names=FEATURE_COLS)
    del X_train, y_train, g_train
    gc.collect()

    # 2. Загружаем только val с позитивами для early stopping
    X_vp, y_vp, g_vp, _, _ = _load_window_xyg("train_candidates.parquet", reqs_meta, val_cutoff, pos_only=True)
    print(f"Val с позитивом (eval_set): {len(X_vp):,} строк, позитивов: {int(y_vp.sum()):,}")

    val_pos_pool = Pool(data=X_vp, label=y_vp, group_id=g_vp, feature_names=FEATURE_COLS)
    del X_vp, y_vp, g_vp
    gc.collect()

    t0 = time.time()
    cb = CatBoostRanker(
        loss_function="YetiRank",
        eval_metric="NDCG:top=10",
        task_type="GPU",
        gpu_ram_part=0.75,
        border_count=128,
        metric_period=CB_METRIC_PERIOD,
        iterations=CB_ITERATIONS,
        learning_rate=CB_LR,
        depth=CB_DEPTH,
        l2_leaf_reg=CB_L2_REG,
        random_seed=SEED,
        verbose=100,
    )
    cb.fit(train_pool, eval_set=val_pos_pool, early_stopping_rounds=CB_EARLY_STOPPING, verbose=100)
    dt = time.time() - t0
    best_it = max(int(cb.get_best_iteration()) + 1, 50)

    imps = cb.get_feature_importance(train_pool)
    imp_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": imps}).sort_values("importance", ascending=False)

    # Освобождаем обучающие пулы ДО загрузки полного val
    del train_pool, val_pos_pool
    gc.collect()

    # 3. Честная оценка на полном val-окне (инференс чанками без val_all_pool)
    X_va, _, _, val_rids, val_items = _load_window_xyg(
        "train_candidates.parquet", reqs_meta, val_cutoff, pos_only=False
    )
    val_scores = _predict_in_chunks(cb, X_va, chunk_size=500_000)
    del X_va
    gc.collect()

    val_eval_df = pd.DataFrame({"request_id": val_rids, "item_id": val_items, "score": val_scores})
    val_rids_set = set(val_rids.tolist())
    tgts = pd.read_parquet("train_targets.parquet", columns=["request_id", "item_id"])
    tgts["request_id"] = tgts["request_id"].astype(str)
    val_tgts = tgts[tgts["request_id"].isin(val_rids_set)]
    targets_by_req = val_tgts.groupby("request_id", sort=False)["item_id"].apply(set).to_dict()
    del tgts, val_tgts

    ndcg_all, hit_rate, ndcg_cond = compute_ranking_metrics(val_eval_df, "score", targets_by_req)
    print(
        f"\nCatBoost YetiRank ({len(FEATURE_COLS)} фичей) | Val NDCG@10 (все): {ndcg_all:.5f} | "
        f"hit_pool: {hit_rate:.4f} | в пуле: {ndcg_cond:.5f} | {dt:.1f}с"
    )
    print("\nТоп-20 важных признаков:")
    print(imp_df.head(20).to_string(index=False))

    del val_eval_df, val_rids, val_items, val_scores, targets_by_req
    gc.collect()

    if RETRAIN_FULL_FOR_PROD:
        print(f"\nДообучение на всех окнах ({best_it} итераций) для прода...", flush=True)
        X_f_parts, y_f_parts, g_f_parts = [], [], []
        gid_off = 0
        for c_val in cutoffs:
            X_c, y_c, g_c, _, _ = _load_window_xyg("train_candidates.parquet", reqs_meta, c_val, pos_only=True)
            if X_c is None:
                continue
            g_c = g_c + np.int32(gid_off)
            gid_off = int(g_c.max()) + 1
            X_f_parts.append(X_c)
            y_f_parts.append(y_c)
            g_f_parts.append(g_c)
        X_full = np.concatenate(X_f_parts, axis=0); del X_f_parts
        y_full = np.concatenate(y_f_parts, axis=0); del y_f_parts
        g_full = np.concatenate(g_f_parts, axis=0); del g_f_parts
        gc.collect()

        full_pool = Pool(data=X_full, label=y_full, group_id=g_full, feature_names=FEATURE_COLS)
        del X_full, y_full, g_full
        gc.collect()

        cb_full = CatBoostRanker(
            loss_function="YetiRank",
            task_type="GPU",
            gpu_ram_part=0.75,
            border_count=128,
            iterations=best_it,
            learning_rate=CB_LR,
            depth=CB_DEPTH,
            l2_leaf_reg=CB_L2_REG,
            random_seed=SEED,
            verbose=100,
        )
        cb_full.fit(full_pool, verbose=100)
        cb_full.save_model(MODEL_PATH)
        del full_pool, cb_full
        print(f"Полная модель сохранена в {MODEL_PATH}", flush=True)
    else:
        cb.save_model(MODEL_PATH)
        print(f"\nМодель сохранена в {MODEL_PATH}", flush=True)

    del cb, reqs_meta
    gc.collect()

def run_build_prod_snapshot(cat_item_ids, cat_group_ids, cat_loc_ids, max_time):
    print("\n--- 3. Сборка суточного снимка кандидатов для прода ---", flush=True)
    req_schema = pq.ParquetFile(REQUESTS_PATH).schema_arrow.names
    req_cols = ["request_id", "user_id", "anchor_item_id"]
    ts_col = next((c for c in ("event_time_offset_us", "request_time_offset_us") if c in req_schema), None)
    if ts_col is not None:
        req_cols.append(ts_col)

    requests = pd.read_parquet(REQUESTS_PATH, columns=req_cols)
    anchors = requests["anchor_item_id"].to_numpy(dtype=np.int64)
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
            cutoff=None,
            future_df=None,
            label="prod_snap",
        )
    snap_meta.to_parquet("prod_requests_meta.parquet", index=False)
    print(f"Сохранен снимок: prod_candidates_snapshot.parquet ({written:,} строк)", flush=True)


def main():
    cat_item_ids = cat_group_ids = cat_loc_ids = None
    max_time = None

    if RUN_STAGE1 or BUILD_PROD_SNAPSHOT:
        cat_item_ids, cat_group_ids, cat_loc_ids = load_catalog_lookup(CATALOG_PATH)
        print(f"Каталог загружен: {len(cat_item_ids):,} активных объявлений", flush=True)
        max_time = get_max_history_time(HISTORY_PATH, PQ_BATCH_SIZE)
        print(
            f"max_time={max_time} | shifts={TRAIN_SHIFTS} | k={K_CANDIDATES} | "
            f"tau={DECAY_TAU_DAYS}д | RP3=({RP3_ALPHA},{RP3_BETA})",
            flush=True,
        )

    if RUN_STAGE1:
        run_stage1_train(cat_item_ids, cat_group_ids, cat_loc_ids, max_time)

    if RUN_TRAIN:
        run_train_catboost()

    if BUILD_PROD_SNAPSHOT:
        run_build_prod_snapshot(cat_item_ids, cat_group_ids, cat_loc_ids, max_time)


if __name__ == "__main__":
    main()