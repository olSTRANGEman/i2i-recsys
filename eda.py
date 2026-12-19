import os
import gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

OUT_DIR = "eda_plots"
PQ_BATCH_SIZE = 500_000


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def eda_catalog(summary_lines):
    if not os.path.exists("catalog.parquet"):
        return None
    print("Анализ catalog.parquet...")
    cat = pd.read_parquet("catalog.parquet")
    summary_lines.append("=== CATALOG ===")
    summary_lines.append(f"Строк: {len(cat):,} | Колонки: {list(cat.columns)}")
    summary_lines.append(f"Пропуски:\n{cat.isna().sum().to_string()}\n")

    if {"microcat_id", "region_id"}.issubset(cat.columns):
        grp_sizes = cat.groupby(["microcat_id", "region_id"], observed=True).size()
        summary_lines.append(
            f"Групп (microcat_id, region_id): {len(grp_sizes):,} | "
            f"медиана размера: {grp_sizes.median():.0f} | p90: {grp_sizes.quantile(0.9):.0f} | "
            f"max: {grp_sizes.max():,}\n"
        )
        plt.figure(figsize=(8, 4.5))
        plt.hist(np.log1p(grp_sizes.to_numpy()), bins=50, color="#4C72B0", edgecolor="white")
        plt.title("Распределение размеров групп (microcat_id, region_id) в log1p")
        plt.xlabel("log1p(число объявлений в группе)")
        plt.ylabel("Количество групп")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "01_catalog_group_sizes.png"), dpi=130)
        plt.close()

    return cat


def eda_history(summary_lines):
    if not os.path.exists("history.parquet"):
        return
    print("Потоковый анализ history.parquet...")
    pf = pq.ParquetFile("history.parquet")
    summary_lines.append("=== HISTORY ===")
    summary_lines.append(f"Всего строк (metadata): {pf.metadata.num_rows:,}")

    min_t, max_t = None, None
    event_counts = {}
    hour_counts = np.zeros(24, dtype=np.int64)
    sample_users = {}

    cols = [c for c in ["user_id", "event_type", "event_time_offset_us"] if c in pf.schema_arrow.names]
    for bi, batch in enumerate(pf.iter_batches(batch_size=PQ_BATCH_SIZE, columns=cols), 1):
        df = batch.to_pandas()
        if "event_type" in df.columns:
            vc = df["event_type"].value_counts()
            for k, v in vc.items():
                event_counts[str(k)] = event_counts.get(str(k), 0) + int(v)

        if "event_time_offset_us" in df.columns:
            t = df["event_time_offset_us"].dropna().to_numpy(dtype=np.int64)
            if len(t):
                bmin, bmax = int(t.min()), int(t.max())
                min_t = bmin if min_t is None else min(min_t, bmin)
                max_t = bmax if max_t is None else max(max_t, bmax)
                hours = ((t // (3600 * 1_000_000)) % 24).astype(np.int64)
                hour_counts += np.bincount(hours, minlength=24)

        # Для оценки распределения активности берём первые 5 батчей
        if bi <= 5 and "user_id" in df.columns:
            for u, cnt in df["user_id"].value_counts().items():
                sample_users[u] = sample_users.get(u, 0) + int(cnt)

        if bi % 20 == 0:
            print(f"  обработано батчей: {bi}")

    if min_t is not None and max_t is not None:
        span_hours = (max_t - min_t) / (3600 * 1_000_000)
        summary_lines.append(
            f"event_time_offset_us: min={min_t}, max={max_t} | "
            f"длина истории ≈ {span_hours:.1f} ч ({span_hours / 24:.2f} сут.)"
        )

    if event_counts:
        summary_lines.append("Типы событий:")
        for k, v in sorted(event_counts.items(), key=lambda x: -x[1]):
            summary_lines.append(f"  {k}: {v:,}")

        plt.figure(figsize=(7, 4))
        keys = list(event_counts.keys())
        vals = [event_counts[k] for k in keys]
        plt.bar(keys, vals, color=["#4C72B0", "#DD8452", "#55A868"][: len(keys)])
        plt.title("Распределение типов событий в history.parquet")
        plt.ylabel("Количество событий")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "02_history_event_types.png"), dpi=130)
        plt.close()

    if hour_counts.sum() > 0:
        plt.figure(figsize=(8, 4))
        plt.bar(np.arange(24), hour_counts, color="#4C72B0", edgecolor="white")
        plt.title("Распределение событий по часам суток (offset mod 24)")
        plt.xlabel("Час")
        plt.ylabel("Количество событий")
        plt.xticks(np.arange(24))
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "03_history_hours.png"), dpi=130)
        plt.close()

    if sample_users:
        act = np.array(list(sample_users.values()), dtype=np.int64)
        summary_lines.append(
            f"Активность юзеров (сэмпл первых 5 батчей, {len(act):,} юзеров): "
            f"медиана={np.median(act):.0f}, p95={np.quantile(act, 0.95):.0f}, "
            f"p99={np.quantile(act, 0.99):.0f}, max={act.max():,}\n"
        )


def eda_train_candidates(summary_lines, cat=None):
    if not os.path.exists("train_candidates.parquet"):
        summary_lines.append("train_candidates.parquet не найден — пропускаем анализ кандидатов и корреляций.")
        return

    print("Анализ train_candidates.parquet...")
    df = pd.read_parquet("train_candidates.parquet")

    if os.path.exists("train_requests.parquet") and cat is not None and "location_id" in cat.columns:
        reqs = pd.read_parquet("train_requests.parquet", columns=["request_id", "anchor_item_id"])
        loc_map = dict(
            zip(
                cat["item_id"].dropna().astype(np.int64),
                cat["location_id"].fillna(-1).astype(np.int32),
            )
        )
        df = df.merge(reqs, on="request_id", how="left")
        cand_loc = df["item_id"].map(loc_map).fillna(-1).astype(np.int32)
        anc_loc = df["anchor_item_id"].map(loc_map).fillna(-2).astype(np.int32)
        df["same_location"] = (cand_loc == anc_loc).astype(np.int8)
        df = df.drop(columns=["anchor_item_id"])

    df["log_pop"] = np.log1p(np.maximum(df["popularity"].to_numpy(dtype=np.float32), 0.0))
    g = df.groupby("request_id", sort=False)
    df["knn_rank"] = g["knn_score"].rank(ascending=False, method="first").astype(np.float32)
    df["pop_rank"] = g["popularity"].rank(ascending=False, method="first").astype(np.float32)

    knn_arr = df["knn_score"].to_numpy(dtype=np.float32)
    max_knn = g["knn_score"].transform("max").to_numpy(dtype=np.float32)
    df["knn_rel"] = np.divide(knn_arr, max_knn, out=np.zeros_like(knn_arr), where=max_knn > 0).astype(np.float32)

    summary_lines.append("=== TRAIN CANDIDATES ===")
    summary_lines.append(
        f"Строк: {len(df):,} | Запросов: {df['request_id'].nunique():,} | "
        f"Позитивов: {int(df['target'].sum()):,} ({df['target'].mean() * 100:.4f}%)"
    )

    # 1. Конверсия по is_knn и same_location
    for col in ["is_knn", "same_location"]:
        if col in df.columns:
            st = df.groupby(col)["target"].agg(["count", "mean", "sum"])
            summary_lines.append(f"\nКонверсия в target по {col}:\n{st.to_string()}")

    # 2. Распределения фичей для target=0 vs target=1 (сэмпл для скорости)
    pos = df[df["target"] == 1]
    neg = df[df["target"] == 0]
    if len(neg) > 200_000:
        neg = neg.sample(200_000, random_state=42)

    plot_cols = ["knn_score", "log_pop", "knn_rank", "pop_rank", "knn_rel"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    axes = axes.ravel()
    for i, col in enumerate(plot_cols):
        ax = axes[i]
        ax.hist(neg[col].to_numpy(), bins=40, density=True, alpha=0.55, label="target=0", color="#4C72B0")
        ax.hist(pos[col].to_numpy(), bins=40, density=True, alpha=0.55, label="target=1", color="#C44E52")
        ax.set_title(col)
        ax.legend()
    axes[-1].axis("off")
    plt.suptitle("Распределение признаков: target=0 vs target=1 (плотность)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_features_by_target.png"), dpi=130)
    plt.close()

    # 3. Конверсия по бинам knn_rank
    bins = [0, 1, 3, 5, 10, 20, 50, 100, 1000]
    df["rank_bin"] = pd.cut(df["knn_rank"], bins=bins, right=True)
    rank_conv = df.groupby("rank_bin", observed=True)["target"].mean()
    plt.figure(figsize=(8, 4))
    plt.bar(rank_conv.index.astype(str), rank_conv.to_numpy() * 100, color="#55A868", edgecolor="white")
    plt.title("Доля позитивов (target=1, %) в зависимости от knn_rank")
    plt.xlabel("Диапазон knn_rank")
    plt.ylabel("target=1 (%)")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_target_rate_by_knn_rank.png"), dpi=130)
    plt.close()

    # 4. Матрица корреляций (Spearman на сэмпле)
    corr_cols = [c for c in ["knn_score", "is_knn", "popularity", "log_pop", "same_location", "knn_rank", "pop_rank", "knn_rel", "target"] if c in df.columns]
    samp = df[corr_cols].sample(min(len(df), 300_000), random_state=42)
    corr = samp.corr(method="spearman")

    summary_lines.append(f"\nSpearman-корреляция с target:\n{corr['target'].sort_values(ascending=False).to_string()}\n")

    plt.figure(figsize=(8.5, 7))
    im = plt.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    ticks = np.arange(len(corr_cols))
    plt.xticks(ticks, corr_cols, rotation=35, ha="right")
    plt.yticks(ticks, corr_cols)
    for r in range(len(corr_cols)):
        for c in range(len(corr_cols)):
            plt.text(c, r, f"{corr.iat[r, c]:.2f}", ha="center", va="center", fontsize=8, color="black")
    plt.title("Spearman-корреляция признаков и target")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "06_spearman_corr.png"), dpi=130)
    plt.close()

    del df, samp
    gc.collect()


def main():
    ensure_dir(OUT_DIR)
    summary_lines = []

    cat = eda_catalog(summary_lines)
    eda_history(summary_lines)
    eda_train_candidates(summary_lines, cat=cat)

    summary_path = os.path.join(OUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"\nГотово! Все графики и сводка сохранены в папку: {OUT_DIR}/")
    print(f"Текстовая сводка: {summary_path}")


if __name__ == "__main__":
    main()