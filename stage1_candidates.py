"""Стадия 1: офлайн-генерация пула кандидатов внутри групп (microcat_id, region_id).

Модуль работает как оркестратор и объединяет:
- stage1_config.py — гиперпараметры, константы и PyArrow-схемы;
- stage1_data.py   — загрузка каталога, фильтрация history.parquet и сборка оконных запросов;
- stage1_graphs.py — дедупликация, статистики, RP3beta, EASE^R, Session, Conv и SVD.

Результат: train_candidates.parquet, train_requests.parquet, train_targets.parquet.
"""

import gc
import math
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from stage1_config import *  # noqa: F401,F403 — реэкспорт настроек для build_prod_snapshot/offline_pipeline
from stage1_data import (  # noqa: F401
    build_window_requests_and_future,
    encode_event_weights,
    get_max_history_time,
    load_catalog_lookup,
    map_items_to_catalog,
    stream_filtered_history,
)
from stage1_graphs import (  # noqa: F401
    build_ease_for_group,
    build_group_csr_with_stats,
    build_session_and_conv_graphs,
    build_svd_for_group,
    compute_item_window_stats,
    dedup_group_interactions,
    query_anchor_cache,
)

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
                    # Взвешенный Reciprocal Rank Fusion по всем графовым источникам + бонус за ту же локацию
                    sc = sum(
                        w / (RRF_K + rmap[c])
                        for rmap, w in (
                            (rp3_rank_map, RRF_W_RP3),
                            (ease_rank_map, RRF_W_EASE),
                            (sess_rank_map, RRF_W_SESS),
                            (conv_rank_map, RRF_W_CONV),
                        )
                        if c in rmap
                    )
                    if anc_loc >= 0:
                        c_li = item_local_map.get(c)
                        if c_li is not None and int(item_loc_by_local[c_li]) == anc_loc:
                            sc *= (1.0 + LOC_BOOST)
                    return sc

                # Добивка оставшихся слотов общим RRF с учётом совпадения локации
                if len(selected_graph) < rem_slots:
                    union_keys = set(rp3_rank_map) | set(ease_rank_map) | set(sess_rank_map) | set(conv_rank_map)
                    fused = sorted(
                        ((_rrf_loc_score(c), c) for c in union_keys if c not in picked and c not in selected_set),
                        key=lambda x: (-x[0], x[1]),
                    )
                    for _, cid_i in fused[: rem_slots - len(selected_graph)]:
                        selected_set.add(cid_i)
                        selected_graph.append(cid_i)

                # Пересортировываем всех отобранных графовых кандидатов по общему RRF + loc_boost,
                # чтобы stage1_rank и порядок в пуле оставались монотонными
                selected_graph.sort(key=lambda c: (-_rrf_loc_score(c), c))
                picked.update(selected_graph)
                ordered_cids.extend(selected_graph)

            if anc_loc >= 0 and anc_loc in pop_by_loc:
                _fill_fallback(ordered_cids, picked, pop_by_loc[anc_loc], anc_id, blocked, k, poploc_src, popfill_src)
            _fill_fallback(ordered_cids, picked, top_pop_global, anc_id, blocked, k, popfill_src)
            if anc_loc >= 0 and anc_loc in cold_by_loc:
                _fill_fallback(ordered_cids, picked, cold_by_loc[anc_loc], anc_id, blocked, k, poploc_src, popfill_src)
            _fill_fallback(ordered_cids, picked, cold_global, anc_id, blocked, k, popfill_src)

            # Заранее готовим пары (вес, индекс_в_B) для EASE и SVD-векторы якоря/профиля юзера
            ea_anc = ease_id_to_idx.get(anc_id) if ease_B is not None else None
            ex_ease_pairs = [
                (EXTRA_ANCHOR_WEIGHTS[wi], ease_id_to_idx[ex_id])
                for wi, ex_id in enumerate(ex_anchors)
                if ease_B is not None and ex_id in ease_id_to_idx
            ]
            svd_anc_vec = svd_V[anc_li] if (svd_V is not None and anc_li is not None) else None
            svd_user_vec = None
            if svd_V is not None:
                u_vec = svd_V[anc_li].copy() if anc_li is not None else np.zeros(svd_V.shape[1], dtype=np.float32)
                for wi, ex_id in enumerate(ex_anchors):
                    ex_li = item_local_map.get(ex_id)
                    if ex_li is not None:
                        u_vec += EXTRA_ANCHOR_WEIGHTS[wi] * svd_V[ex_li]
                unorm = float(np.linalg.norm(u_vec))
                if unorm > 1e-8:
                    svd_user_vec = u_vec / unorm

            # Записываем сырые фичи по каждому кандидату пула в буферы out_buf
            u_steps_map = user_item_step.get(uid, {})
            rel = targets_by_req.get(rid) if is_labeled else None
            for s1_pos, cid_i in enumerate(ordered_cids, 1):
                # Для EASE при отсутствии в топ-N кеше добираем точное значение из матрицы B (с сохранением знака)
                ec = ease_id_to_idx.get(cid_i)
                e_p = ease_p[cid_i] if cid_i in ease_p else (float(ease_B[ea_anc, ec]) if (ea_anc is not None and ec is not None) else 0.0)
                e_m = multi_ease[cid_i] if cid_i in multi_ease else (sum(ew * float(ease_B[ea_ex, ec]) for ew, ea_ex in ex_ease_pairs) if (ex_ease_pairs and ec is not None) else 0.0)

                in_p = 1 if (cid_i in primary_rp3 or cid_i in strong_p) else 0
                in_m = 1 if (cid_i in multi_rp3 or cid_i in multi_strong) else 0

                if is_labeled:
                    out_buf["cutoff_us"].append(cutoff_val)
                    out_buf["target"].append(1 if cid_i in rel else 0)

                # История взаимодействий конкретного юзера с данным кандидатом
                st_u = uhist.get(cid_i)
                if st_u is not None:
                    u_cols = (
                        min(st_u[0], 32000), min(st_u[1], 32000),
                        st_u[2] / 3600.0 if st_u[2] < inf_val else float("nan"),
                        st_u[3] / 3600.0 if st_u[3] < inf_val else float("nan"),
                        st_u[4] / 3600.0 if st_u[4] < inf_val else float("nan"),
                        st_u[5] / 3600.0 if st_u[5] < inf_val else float("nan"),
                        min(st_u[6], 32000), min(st_u[8], 32000), min(u_steps_map.get(cid_i, 0), 32000),
                    )
                else:
                    u_cols = (0, 0, float("nan"), float("nan"), float("nan"), float("nan"), 0, 0, 0)

                # Оконные статистики, степени, локация и косинусная близость в SVD-пространстве
                li = item_local_map.get(cid_i)
                if li is not None and item_stats is not None:
                    row_st = item_stats[li]
                    for si, sname in enumerate(STAT_NAMES):
                        out_buf[sname].append(float(row_st[si]))
                    c_loc = int(item_loc_by_local[li])
                    if svd_V is not None:
                        c_vec = svd_V[li]
                        svd_a = float(np.dot(svd_anc_vec, c_vec)) if svd_anc_vec is not None else 0.0
                        svd_u = float(np.dot(svd_user_vec, c_vec)) if svd_user_vec is not None else 0.0
                    else:
                        svd_a = svd_u = 0.0
                    item_cols = (
                        float(item_last_age_h[li]), float(item_first_age_h[li]),
                        float(item_last_msg_age_h[li]), float(smart_pop[li]),
                        int(item_deg_knn[li]), int(item_deg_strong[li]), svd_a, svd_u,
                    )
                else:
                    for sname in STAT_NAMES:
                        out_buf[sname].append(0.0)
                    c_loc = cold_loc_map.get(cid_i, -1)
                    item_cols = (float("nan"), float("nan"), float("nan"), 0.0, 0, 0, 0.0, 0.0)

                # Прямая запись полей без промежуточного словаря на каждую строку
                out_buf["request_id"].append(rid)
                out_buf["item_id"].append(cid_i)
                out_buf["knn_score"].append(primary_cos.get(cid_i, 0.0))
                out_buf["knn_shrunk"].append(primary_shr.get(cid_i, 0.0))
                out_buf["rp3_score"].append(primary_rp3.get(cid_i, 0.0))
                out_buf["multi_knn_score"].append(multi_cos.get(cid_i, 0.0))
                out_buf["multi_rp3_score"].append(multi_rp3.get(cid_i, 0.0))
                out_buf["max_multi_rp3_score"].append(max_multi_rp3.get(cid_i, 0.0))
                out_buf["multi_knn_hits"].append(min(multi_hits.get(cid_i, 0), 127))
                out_buf["strong_knn_score"].append(strong_p.get(cid_i, 0.0))
                out_buf["strong_multi_knn_score"].append(multi_strong.get(cid_i, 0.0))
                out_buf["ease_score"].append(e_p)
                out_buf["multi_ease_score"].append(e_m)
                out_buf["is_ease"].append(1 if cid_i in ease_rank_map else 0)
                out_buf["sess_score"].append(sess_p.get(cid_i, 0.0))
                out_buf["multi_sess_score"].append(multi_sess.get(cid_i, 0.0))
                out_buf["sess_bwd_score"].append(sess_bwd_p.get(cid_i, 0.0))
                out_buf["is_sess"].append(1 if cid_i in sess_rank_map else 0)
                out_buf["conv_score"].append(conv_p.get(cid_i, 0.0))
                out_buf["multi_conv_score"].append(multi_conv.get(cid_i, 0.0))
                out_buf["is_conv"].append(1 if cid_i in conv_rank_map else 0)
                out_buf["is_knn"].append(1 if (in_p or in_m) else 0)
                out_buf["is_knn_primary"].append(in_p)
                out_buf["is_user_hist"].append(1 if cid_i in uhist_src else 0)
                out_buf["is_pop_loc"].append(1 if cid_i in poploc_src else 0)
                out_buf["is_pop_fill"].append(1 if cid_i in popfill_src else 0)
                out_buf["stage1_rank"].append(s1_pos)
                out_buf["same_location"].append(1 if (anc_loc >= 0 and c_loc == anc_loc) else 0)

                (
                    u_v, u_f, u_lv, u_lf, u_la, u_fa, u_ns, u_vaf, u_st
                ) = u_cols
                out_buf["u_item_views"].append(u_v)
                out_buf["u_item_favs"].append(u_f)
                out_buf["u_item_last_view_age_h"].append(u_lv)
                out_buf["u_item_last_fav_age_h"].append(u_lf)
                out_buf["u_item_last_age_h"].append(u_la)
                out_buf["u_item_first_age_h"].append(u_fa)
                out_buf["u_item_n_sessions"].append(u_ns)
                out_buf["u_item_views_after_fav"].append(u_vaf)
                out_buf["u_item_step_from_end"].append(u_st)

                il_age, if_age, im_age, spop_v, deg_k, deg_s, svd_a, svd_u = item_cols
                out_buf["item_last_age_h"].append(il_age)
                out_buf["item_first_age_h"].append(if_age)
                out_buf["item_last_msg_age_h"].append(im_age)
                out_buf["smart_pop"].append(spop_v)
                out_buf["knn_item_deg"].append(deg_k)
                out_buf["knn_item_strong_deg"].append(deg_s)
                out_buf["svd_anc_cos"].append(svd_a)
                out_buf["svd_user_cos"].append(svd_u)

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
