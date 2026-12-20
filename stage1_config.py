"""Константы, гиперпараметры и PyArrow-схемы Stage 1."""

import numpy as np
import pyarrow as pa

# ==================== НАСТРОЙКИ STAGE 1 ====================
TRAIN_SHIFTS = [1, 2, 3, 4, 5]  # shift=1 -> валидация, shifts 2..5 -> трейн с затуханием по времени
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
EASE_LAMBDA_MULT = 10.0  # масштабируется от средней диагонали матрицы Грама G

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
USER_SESSION_GAP_S = 1800  # пауза >30 мин делит визиты юзера на отдельные сессии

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
