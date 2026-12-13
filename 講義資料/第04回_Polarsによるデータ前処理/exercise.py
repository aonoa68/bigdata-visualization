"""
第04回 演習スクリプト: Polars の遅延評価によるデータ前処理と可視化
==================================================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香

このスクリプトでは Polars の LazyFrame（遅延評価）を中心に、
メモリ効率の良い前処理パイプラインを体験します。

実行方法:
    python exercise.py

事前準備:
    pip install polars pandas matplotlib numpy pyarrow
"""

import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# 日本語フォント設定
matplotlib.rcParams["font.family"] = ["Hiragino Sans", "MS Gothic", "DejaVu Sans"]
warnings.filterwarnings("ignore")

# =========================================================
# ヒント辞書
# =========================================================

HINTS = {
    1: [
        # L1: 方向性のみ
        "LazyFrame のフィルタリングには .filter() を使います。\n"
        "比較演算子（>=）を Polars の式として書く方法を探してみましょう。",
        # L2: 使うべきAPIや手順
        "Polars の列参照には pl.col('列名') を使います。\n"
        "比較式: pl.col('noise_level') >= 60\n"
        ".sort() の降順は descending=True オプションで指定します。",
        # L3: コードの断片
        ".filter(pl.col('noise_level') >= 60)\n"
        ".sort('avg_stress', descending=True)\n"
        "-- descending=True を忘れると昇順（小さい順）になります。",
    ],
    2: [
        # L1
        "新しい列を追加するには .with_columns([...]) を使います。\n"
        "2つの列の差を計算する算術式を Polars で書く方法を考えてください。",
        # L2
        "Polars の列同士の演算: pl.col('列A') - pl.col('列B')\n"
        ".alias('新列名') で計算結果に名前を付けます。\n"
        ".with_columns([ (式).alias('comfort_index') ]) という形になります。",
        # L3
        "(pl.col('happiness_score') - pl.col('stress_score')).alias('comfort_index')\n"
        "-- 括弧を忘れると優先順位の問題で .alias() がうまく付きません。",
    ],
    3: [
        # L1
        "欠損値を特定のグループの統計量で補完するには、\n"
        "ウィンドウ集計（.over()）と .fill_null() を組み合わせます。",
        # L2
        ".fill_null(式) で欠損を埋めます。\n"
        "pl.col('列名').median().over('グループ列') でグループ別中央値を計算します。\n"
        "over() の引数に 'location_id' を指定すると地点ごとになります。",
        # L3
        "pl.col('happiness_score')\n"
        "    .fill_null(\n"
        "        pl.col('happiness_score').median().over('location_id')\n"
        "    )\n"
        "    .alias('filled_happiness')",
    ],
    4: [
        # L1
        "まず月ごと・場所種別ごとに平均 PM2.5 を集計し、\n"
        "その後 .pivot() で縦長データを横広に変換します。",
        # L2
        "Polars の .pivot() の引数:\n"
        "  on='month'          -- 新しい列名になる変数\n"
        "  index='place_type'  -- 行インデックスになる変数\n"
        "  values='avg_pm25'   -- セルに入る値\n"
        "aggregate_function='first' を指定します。",
        # L3
        "df_pm25_pivot = lf_pm25_monthly.pivot(\n"
        "    on='month',\n"
        "    index='place_type',\n"
        "    values='avg_pm25',\n"
        "    aggregate_function='first',\n"
        ")",
    ],
    5: [
        # L1
        "複数の処理（フィルタ・新列追加・集計）を1つのパイプラインに\n"
        "メソッドチェーンでつなげます。夏は7月以降（month >= 7）です。",
        # L2
        "手順:\n"
        "1. .with_columns() で month 列を作成\n"
        "2. .filter(pl.col('month') >= 7) で夏だけ絞り込む\n"
        "3. .with_columns() で comfort_index = happiness - stress を追加\n"
        "4. .group_by(['place_type', 'location_id']) で集計\n"
        "5. さらに .group_by('place_type') で場所種別ごとにまとめる",
        # L3
        ".filter(pl.col('month') >= 7)          # 7月以降\n"
        ".with_columns(\n"
        "    (pl.col('happiness_score') - pl.col('stress_score')).alias('comfort_index')\n"
        ")\n"
        ".group_by(['place_type', 'location_id'])\n"
        ".agg(pl.col('comfort_index').mean().alias('avg_comfort'))\n"
        ".group_by('place_type')\n"
        ".agg([\n"
        "    pl.col('avg_comfort').mean().alias('mean_comfort'),\n"
        "    pl.len().alias('n_locations'),\n"
        "])",
    ],
}


# =========================================================
# 自動チェック関数
# =========================================================

def build_checks(df):
    """演習結果を自動チェックするタプルリストを返す。"""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import check_file_exists, check_shape, check_columns

    # df は演習5の result_ex5_ans（Polars DataFrame）を想定
    # check_shape / check_columns は .columns を参照するので Polars でも動作する

    checks = [
        check_file_exists(
            Path(__file__).parent / "ex4_pm25_trend.png",
            "ex4_pm25_trend.png",
        ),
        check_file_exists(
            Path(__file__).parent / "ex5_summer_comfort.png",
            "ex5_summer_comfort.png",
        ),
        check_shape(df, 1, "演習5 集計結果"),
        check_columns(df, ["place_type", "mean_comfort", "n_locations"], "演習5 集計結果"),
    ]

    # 演習1: フィルタ後の行数確認
    try:
        r1 = (
            pl.scan_parquet(PARQUET_PATH)
            .filter(pl.col("noise_level") >= 60)
            .group_by("place_type")
            .agg([
                pl.col("stress_score").mean().alias("avg_stress"),
                pl.len().alias("n"),
            ])
            .collect()
        )
        checks.append(check_shape(r1, 1, "演習1（noise_level >= 60 フィルタ後）"))
        checks.append(check_columns(r1, ["place_type", "avg_stress", "n"], "演習1"))
    except Exception:
        checks.append(("演習1 クエリが実行できる", False, "result_ex1_ans を確認してください"))

    # 演習3: 欠損補完後の null 数が 0
    try:
        rng2 = np.random.default_rng(seed=99)
        df_full2 = pl.read_parquet(PARQUET_PATH)
        mask2 = rng2.random(len(df_full2)) < 0.05
        hap2 = df_full2["happiness_score"].to_list()
        for i, m in enumerate(mask2):
            if m:
                hap2[i] = None
        df_null2 = df_full2.with_columns(
            pl.Series("happiness_score", hap2, dtype=pl.Float64)
        )
        r3 = (
            df_null2.lazy()
            .with_columns([
                pl.col("happiness_score")
                    .fill_null(pl.col("happiness_score").median().over("location_id"))
                    .alias("filled_happiness")
            ])
            .collect()
        )
        null_left = r3["filled_happiness"].null_count()
        checks.append((
            "演習3: 補完後の欠損数が 0",
            null_left == 0,
            f"欠損が {null_left} 件残っています。.over('location_id') を確認してください",
        ))
    except Exception:
        checks.append(("演習3 クエリが実行できる", False, "result_ex3_ans を確認してください"))

    return checks

# =========================================================
# データ準備
# =========================================================

def ensure_parquet(parquet_path: Path) -> None:
    """
    Parquet ファイルが存在しなければ shared_data.py で生成して保存する。

    Parameters
    ----------
    parquet_path : Path
        保存先 Parquet ファイルのパス
    """
    if parquet_path.exists():
        return

    print("Parquet ファイルが見つかりません。shared_data.py でデータを生成します...")
    shared_data_dir = parquet_path.parent.parent
    sys.path.insert(0, str(shared_data_dir))
    try:
        from shared_data import load_data  # type: ignore
        df_pd = load_data(cache=False)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df_pd.to_parquet(parquet_path, index=False)
        print(f"  -> {parquet_path} に保存しました。")
    except ImportError:
        print("  [エラー] shared_data.py が見つかりません。")
        sys.exit(1)


PARQUET_PATH = Path(__file__).resolve().parent.parent / "data" / "city_emotion.parquet"
ensure_parquet(PARQUET_PATH)

print(f"\nParquet を Polars で読み込み中: {PARQUET_PATH}")


# =========================================================
# LazyFrame の基本
#   scan_parquet() はファイルを「まだ読まない」。
#   .collect() を呼んだ時点で初めて実行される。
# =========================================================
print("\n=== LazyFrame の基本 ===")

# LazyFrame を作成（ファイルはまだ読まれない）
lf = pl.scan_parquet(PARQUET_PATH)

# クエリプランを表示（どのような最適化が行われるか）
print("クエリプラン（最適化前）:")
print(lf.explain(optimized=False))
print("\nクエリプラン（最適化後）:")
print(lf.explain(optimized=True))


# =========================================================
# デモ 1: フィルタリングと集計
#   公園・住宅地に絞り、幸福感スコアの基本統計を出す
# =========================================================
print("\n=== デモ1: フィルタリング + 集計（LazyFrame）===")

# Polars (LazyFrame)
result_pl = (
    lf
    .filter(pl.col("place_type").is_in(["公園", "住宅地"]))          # 行フィルタ
    .group_by("place_type")
    .agg([
        pl.col("happiness_score").mean().alias("avg_happiness"),
        pl.col("happiness_score").std().alias("std_happiness"),
        pl.col("happiness_score").min().alias("min_happiness"),
        pl.col("happiness_score").max().alias("max_happiness"),
        pl.len().alias("n"),
    ])
    .sort("avg_happiness", descending=True)
    .collect()  # ここで初めて実行される
)
print("Polars 結果:")
print(result_pl)

# Pandas で同じ処理を書くと（参考）
# df_pd = pd.read_parquet(PARQUET_PATH)
# result_pd = (
#     df_pd[df_pd["place_type"].isin(["公園", "住宅地"])]
#     .groupby("place_type")["happiness_score"]
#     .agg(["mean", "std", "min", "max", "count"])
#     .rename(columns={"mean": "avg_happiness", ...})
#     .sort_values("avg_happiness", ascending=False)
# )
# -- Pandas は filter 時点でデータ全体を読む。Polars は scan_parquet + filter を
#    まとめて最適化してから実行するため、大規模データでメモリを節約できる。

# 可視化
df_demo1 = result_pl.to_pandas()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(df_demo1["place_type"], df_demo1["avg_happiness"],
       yerr=df_demo1["std_happiness"], capsize=5, color=["olivedrab", "steelblue"])
ax.set_ylabel("平均幸福感スコア（±SD）")
ax.set_title("公園・住宅地の幸福感スコア比較")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "demo1_filter_agg.png", dpi=120)
plt.close()
print("  -> demo1_filter_agg.png を保存しました。")


# =========================================================
# デモ 2: 型変換と文字列操作
#   week 列（Datetime）から月・年を抽出し、月別集計を行う
# =========================================================
print("\n=== デモ2: 型変換・文字列操作 ===")

result_month = (
    lf
    .with_columns([
        pl.col("week").cast(pl.Datetime).dt.month().alias("month"),  # 月を抽出（型変換）
        pl.col("place_type")
            .str.replace("施設", "SC")                               # 文字列置換
            .alias("place_type_short"),
    ])
    .group_by(["month", "place_type_short"])
    .agg([
        pl.col("happiness_score").mean().alias("avg_happiness"),
        pl.col("stress_score").mean().alias("avg_stress"),
    ])
    .sort(["place_type_short", "month"])
    .collect()
)
print("月別集計（Polars）:")
print(result_month.head(15))

# Pandas で同じ処理を書くと（参考）
# df_pd["month"] = pd.to_datetime(df_pd["week"]).dt.month
# df_pd["place_type_short"] = df_pd["place_type"].str.replace("施設", "SC")
# result_pd = df_pd.groupby(["month", "place_type_short"])[["happiness_score", "stress_score"]].mean()
# -- Polars の .str.replace() / .dt.month() はメソッドチェーンで書け、
#    かつ遅延評価のまま最適化される点が異なる。

# 可視化: 月ごとの幸福感平均を折れ線グラフ
df_month = result_month.to_pandas()
fig, ax = plt.subplots(figsize=(10, 5))
for pt, grp in df_month.groupby("place_type_short"):
    grp_sorted = grp.sort_values("month")
    ax.plot(grp_sorted["month"], grp_sorted["avg_happiness"], marker="o", label=pt)
ax.set_xlabel("月")
ax.set_ylabel("平均幸福感スコア")
ax.set_title("月別 × 場所種別の平均幸福感スコア")
ax.legend()
ax.set_xticks(range(4, 10))
plt.tight_layout()
plt.savefig(Path(__file__).parent / "demo2_monthly.png", dpi=120)
plt.close()
print("  -> demo2_monthly.png を保存しました。")


# =========================================================
# デモ 3: 欠損値処理
#   意図的に欠損値を混入させ、Polars で補完する方法を示す
# =========================================================
print("\n=== デモ3: 欠損値処理 ===")

# サンプルとして読み込み後に欠損を混入（デモ用）
rng = np.random.default_rng(seed=99)
df_full = pl.read_parquet(PARQUET_PATH)

# 幸福感スコアの 5% をランダムに null にする
mask = rng.random(len(df_full)) < 0.05
happiness_with_null = df_full["happiness_score"].to_list()
for i, m in enumerate(mask):
    if m:
        happiness_with_null[i] = None

df_with_null = df_full.with_columns(
    pl.Series("happiness_score", happiness_with_null, dtype=pl.Float64)
)

print(f"欠損数（happiness_score）: {df_with_null['happiness_score'].null_count()}")

# 欠損値処理パターン
df_filled = (
    df_with_null.lazy()
    .with_columns([
        # 方法1: 定数で埋める
        pl.col("happiness_score").fill_null(5.0).alias("fill_constant"),
        # 方法2: 前の値で埋める（時系列データに有効）
        # 地点ごとに前の値で埋める（行は地点・週の順に並んでいる前提）
        pl.col("happiness_score")
            .forward_fill()
            .over("location_id")
            .alias("fill_forward"),
        # 方法3: 場所種別ごとの平均で埋める
        pl.col("happiness_score")
            .fill_null(pl.col("happiness_score").mean().over("place_type"))
            .alias("fill_group_mean"),
    ])
    .collect()
)
print("欠損値処理後（最初の5行）:")
print(df_filled.select(
    ["location_id", "week", "happiness_score",
     "fill_constant", "fill_forward", "fill_group_mean"]
).head(5))

# Pandas で同じ処理を書くと（参考）
# df_pd["fill_constant"] = df_pd["happiness_score"].fillna(5.0)
# df_pd["fill_forward"] = df_pd.groupby("location_id")["happiness_score"].ffill()
# group_mean = df_pd.groupby("place_type")["happiness_score"].transform("mean")
# df_pd["fill_group_mean"] = df_pd["happiness_score"].fillna(group_mean)
# -- Polars の .over("place_type") はウィンドウ集計をインライン計算する。
#    Pandas は .transform() が別途必要になる。


# =========================================================
# デモ 4: ピボット（縦→横変換）
#   場所種別 × 月 のクロス表を作る
# =========================================================
print("\n=== デモ4: ピボット ===")

# まず月列を作成してから pivot
lf_monthly = (
    lf
    .with_columns(
        pl.col("week").cast(pl.Datetime).dt.month().alias("month")
    )
    .group_by(["place_type", "month"])
    .agg(pl.col("happiness_score").mean().round(2).alias("avg_happiness"))
    .sort(["place_type", "month"])
    .collect()
)

# Polars の pivot（縦→横変換）
df_pivot = lf_monthly.pivot(
    on="month",           # 列名になる変数
    index="place_type",   # 行インデックス
    values="avg_happiness",
    aggregate_function="first",
)
print("ピボット結果（場所種別 × 月の平均幸福感）:")
print(df_pivot)

# Pandas で同じ処理を書くと（参考）
# df_pd_pivot = lf_monthly.to_pandas().pivot(
#     index="place_type", columns="month", values="avg_happiness"
# )
# -- Polars の pivot は on/index/values パラメータを使う。Pandas は columns/index/values。

# ヒートマップで可視化
import matplotlib.colors as mcolors
df_pivot_pd = df_pivot.to_pandas().set_index("place_type")
df_pivot_pd = df_pivot_pd.reindex(sorted(df_pivot_pd.columns, key=int), axis=1)

fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(df_pivot_pd.values, aspect="auto", cmap="RdYlGn", vmin=4, vmax=9)
ax.set_xticks(range(len(df_pivot_pd.columns)))
ax.set_xticklabels([f"{c}月" for c in df_pivot_pd.columns])
ax.set_yticks(range(len(df_pivot_pd.index)))
ax.set_yticklabels(df_pivot_pd.index)
for i in range(len(df_pivot_pd.index)):
    for j in range(len(df_pivot_pd.columns)):
        val = df_pivot_pd.iloc[i, j]
        if not np.isnan(val):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9)
plt.colorbar(im, ax=ax, label="平均幸福感スコア")
ax.set_title("場所種別 × 月の平均幸福感スコア（ヒートマップ）")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "demo4_pivot_heatmap.png", dpi=120)
plt.close()
print("  -> demo4_pivot_heatmap.png を保存しました。")


# =========================================================
# 演習問題
#   各問の # TODO: ___ を正しい Polars コードに書き換えてください。
#   答えは # 解答例: のコメントに記載しています。
# =========================================================
print("\n" + "=" * 60)
print("演習問題")
print("=" * 60)


# ----------------------------------------------------------
# 演習1 [フィルタリング]
#   騒音レベルが 60dB 以上の行だけを抽出し、
#   場所種別ごとの平均ストレスを求めてください。
#   出力列: place_type, avg_stress, n
# ----------------------------------------------------------
print("\n--- 演習1: 高騒音地点のストレス集計 ---")

# 穴埋めテンプレート（このままでは実行エラーになります。___ を書き換えて試してください）
# result_ex1 = (
#     lf
#     .filter(pl.col("noise_level") ___ 60)      # TODO: ___ を >= に変える
#     .group_by("place_type")
#     .agg([
#         pl.col("stress_score").mean().alias("avg_stress"),
#         pl.len().alias("n"),
#     ])
#     .sort("avg_stress", descending=___)          # TODO: ___ を True に変える
#     .collect()
# )
# 解答例: .filter(pl.col("noise_level") >= 60) / descending=True

result_ex1_ans = (
    lf
    .filter(pl.col("noise_level") >= 60)
    .group_by("place_type")
    .agg([
        pl.col("stress_score").mean().alias("avg_stress"),
        pl.len().alias("n"),
    ])
    .sort("avg_stress", descending=True)
    .collect()
)
print(result_ex1_ans)


# ----------------------------------------------------------
# 演習2 [with_columns: 新列の追加]
#   「快適度指数」を新列 comfort_index として追加してください。
#   快適度指数 = happiness_score - stress_score
#   (値が正なら快適、負なら不快)
# ----------------------------------------------------------
print("\n--- 演習2: 快適度指数の追加（with_columns）---")

# 穴埋めテンプレート（___ を書き換えて試してください）
# result_ex2 = (
#     lf
#     .with_columns([
#         (pl.col("___") - pl.col("stress_score")).alias("comfort_index")  # TODO: ___ を happiness_score に変える
#     ])
#     .select(["location_id", "place_type", "week", "happiness_score", "stress_score", "comfort_index"])
#     .limit(10)
#     .collect()
# )
# 解答例: pl.col("happiness_score") - pl.col("stress_score")

result_ex2_ans = (
    lf
    .with_columns([
        (pl.col("happiness_score") - pl.col("stress_score")).alias("comfort_index")
    ])
    .select(["location_id", "place_type", "week", "happiness_score", "stress_score", "comfort_index"])
    .limit(10)
    .collect()
)
print(result_ex2_ans)


# ----------------------------------------------------------
# 演習3 [欠損値処理]
#   デモ3 で作成した df_with_null を使います。
#   happiness_score の欠損を「各地点（location_id）の中央値」で補完してください。
# ----------------------------------------------------------
print("\n--- 演習3: 地点別中央値による欠損補完 ---")

# 穴埋めテンプレート（___ を書き換えて試してください）
# result_ex3 = (
#     df_with_null.lazy()
#     .with_columns([
#         pl.col("happiness_score")
#             .fill_null(
#                 pl.col("happiness_score").median().over("___")  # TODO: ___ を location_id に変える
#             )
#             .alias("filled_happiness")
#     ])
#     .collect()
# )
# 解答例: .over("location_id")

result_ex3_ans = (
    df_with_null.lazy()
    .with_columns([
        pl.col("happiness_score")
            .fill_null(
                pl.col("happiness_score").median().over("location_id")
            )
            .alias("filled_happiness")
    ])
    .collect()
)
null_remaining = result_ex3_ans["filled_happiness"].null_count()
print(f"補完後の欠損数: {null_remaining}（0 なら成功）")
print(result_ex3_ans.select(["location_id", "week", "happiness_score", "filled_happiness"]).head(5))


# ----------------------------------------------------------
# 演習4 [ピボット + 可視化]
#   場所種別 × 月 の「平均 PM2.5 値」のクロス表を作ってください。
#   さらに各行（場所種別）の月ごとの変化を折れ線グラフで描いてください。
# ----------------------------------------------------------
print("\n--- 演習4: PM2.5 のピボット + 可視化 ---")

lf_pm25_monthly = (
    lf
    .with_columns(
        pl.col("week").cast(pl.Datetime).dt.month().alias("month")
    )
    .group_by(["place_type", "month"])
    .agg(pl.col("pm25").mean().round(1).alias("avg_pm25"))  # TODO: ___ を pm25 に変える（すでに正解）
    .sort(["place_type", "month"])
    .collect()
)
# 解答例: pl.col("pm25").mean().round(1)（そのまま）

# 穴埋めテンプレート（___ を書き換えて試してください）
# df_pm25_pivot = lf_pm25_monthly.pivot(
#     on="month",
#     index="___",        # TODO: ___ を place_type に変える
#     values="avg_pm25",
#     aggregate_function="first",
# )
# 解答例: index="place_type"

df_pm25_pivot_ans = lf_pm25_monthly.pivot(
    on="month",
    index="place_type",
    values="avg_pm25",
    aggregate_function="first",
)
print("PM2.5 ピボット:")
print(df_pm25_pivot_ans)

# 可視化
df_pm25 = lf_pm25_monthly.to_pandas()
fig, ax = plt.subplots(figsize=(10, 5))
for pt, grp in df_pm25.groupby("place_type"):
    grp_s = grp.sort_values("month")
    ax.plot(grp_s["month"], grp_s["avg_pm25"], marker="s", label=pt)
ax.set_xlabel("月")
ax.set_ylabel("平均 PM2.5 (μg/m³)")
ax.set_title("月別 × 場所種別の平均 PM2.5 推移")
ax.legend()
ax.set_xticks(range(4, 10))
plt.tight_layout()
plt.savefig(Path(__file__).parent / "ex4_pm25_trend.png", dpi=120)
plt.close()
print("  -> ex4_pm25_trend.png を保存しました。")


# ----------------------------------------------------------
# 演習5 [統合課題] LazyFrame パイプライン + 可視化
#   以下の処理を1つの LazyFrame パイプラインで実装してください：
#   1. 夏（7月以降）のデータだけを抽出する
#   2. 快適度指数（happiness - stress）を新列として追加
#   3. 場所種別・地点ごとに快適度指数の平均を集計
#   4. 場所種別ごとに平均快適度指数を横軸、地点数を縦軸として散布図を描く
# ----------------------------------------------------------
print("\n--- 演習5: 統合パイプライン ---")

# 穴埋めテンプレート（___ を書き換えて試してください）
# result_ex5 = (
#     lf
#     .with_columns(
#         pl.col("week").cast(pl.Datetime).dt.month().alias("month")
#     )
#     .filter(pl.col("month") >= ___)               # TODO: ___ を 7 に変える（夏=7月以降）
#     .with_columns(
#         (pl.col("happiness_score") - pl.col("stress_score")).alias("comfort_index")
#     )
#     .group_by(["place_type", "location_id"])
#     .agg(pl.col("comfort_index").mean().alias("avg_comfort"))
#     .group_by("___")                               # TODO: ___ を place_type に変える
#     .agg([
#         pl.col("avg_comfort").mean().alias("mean_comfort"),
#         pl.len().alias("n_locations"),
#     ])
#     .collect()
# )
# 解答例: .filter(pl.col("month") >= 7) / .group_by("place_type")

result_ex5_ans = (
    lf
    .with_columns(
        pl.col("week").cast(pl.Datetime).dt.month().alias("month")
    )
    .filter(pl.col("month") >= 7)
    .with_columns(
        (pl.col("happiness_score") - pl.col("stress_score")).alias("comfort_index")
    )
    .group_by(["place_type", "location_id"])
    .agg(pl.col("comfort_index").mean().alias("avg_comfort"))
    .group_by("place_type")
    .agg([
        pl.col("avg_comfort").mean().alias("mean_comfort"),
        pl.len().alias("n_locations"),
    ])
    .collect()
)
print("演習5 結果:")
print(result_ex5_ans)

df_ex5 = result_ex5_ans.to_pandas()
fig, ax = plt.subplots(figsize=(7, 5))
for _, row in df_ex5.iterrows():
    ax.scatter(row["mean_comfort"], row["n_locations"], s=100)
    ax.annotate(row["place_type"], (row["mean_comfort"], row["n_locations"]),
                textcoords="offset points", xytext=(5, 3), fontsize=9)
ax.axvline(0, color="gray", linewidth=0.8, linestyle="--")
ax.set_xlabel("平均快適度指数（幸福感 − ストレス）")
ax.set_ylabel("地点数")
ax.set_title("夏（7–9月）の場所種別ごとの快適度指数と地点数")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "ex5_summer_comfort.png", dpi=120)
plt.close()
print("  -> ex5_summer_comfort.png を保存しました。")

print("\n演習完了！生成されたグラフを確認してください。")


# =========================================================
# エントリーポイント（layer1_helper 統合）
# =========================================================

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第04回 演習: Polars 遅延評価（LazyFrame）によるデータ前処理")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        if args.check:
            run_checks(build_checks(result_ex5_ans))
    except Exception as e:
        explain_error(e)
