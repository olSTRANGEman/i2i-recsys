"""Дедупликация, оконные статистики и графовые/матричные модели Stage 1 (RP3beta, EASE^R, Session, Conv, SVD)."""

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD

from stage1_config import (
    CONV_GAP_TAU_S,
    CONV_LOOKBACK,
    CONV_SHRINK,
    CONV_STEP_DECAY,
    CONV_WIN_S,
    DECAY_TAU_S,
    EASE_LAMBDA_MAX,
    EASE_LAMBDA_MIN,
    EASE_LAMBDA_MULT,
    EASE_MAX_ITEMS,
    EASE_MIN_DEG,
    INF_AGE_S,
    MAX_USER_ITEMS,
    PER_ANCHOR_TOP,
    RP3_ALPHA,
    RP3_BETA,
    SEED,
    SESSION_GAP_TAU_S,
    SESSION_LOOKBACK,
    SESSION_STEP_DECAY,
    SESSION_WIN_S,
    SESS_SHRINK,
    SHRINK_DEG,
    SVD_DIM,
    USER_DEG_SMOOTH,
    WIN_3D_S,
    WIN_6H_S,
    WIN_24H_S,
    WIN_28D_S,
    W_FAV,
    W_MSG,
    W_VIEW,
)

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


