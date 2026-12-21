"""
第07回 演習: k-means クラスタリングによる地点分類と可視化
ビッグデータ応用Ⅰ〔データの可視化〕 / 担当: 小野原彩香

目標:
  1. 地点ごとに特徴量を集計し、StandardScaler で正規化する
  2. エルボー法で最適な k を視覚的に判断する
  3. k-means (k=5) でクラスタリングし、PCA 散布図で色分け可視化する
  4. クラスタ重心のレーダーチャートで各クラスタの特徴を読み取る

実行方法:
  python exercise.py

依存ライブラリ:
  numpy, pandas, scikit-learn, matplotlib
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# shared_data.py が一階層上にある場合のパス解決
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared_data import load_data

# 日本語フォント設定（macOS 標準の Hiragino を優先）
matplotlib.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro",
                                      "Yu Gothic", "Meiryo", "sans-serif"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 乱数シード（再現性確保）
SEED = 42

# クラスタリングに使用する特徴量
FEATURE_COLS = [
    "temperature",
    "noise_level",
    "green_ratio",
    "crowd_density",
    "pm25",
    "happiness_score",
    "stress_score",
    "sentiment_score",
]

# 特徴量の日本語ラベル（レーダーチャート用）
FEATURE_LABELS = [
    "気温",
    "騒音",
    "緑化率",
    "混雑度",
    "PM2.5",
    "幸福感",
    "ストレス",
    "感情極性",
]

# クラスタ数
K_BEST = 5


# ──────────────────────────────────────────────
# 1. データ準備
# ──────────────────────────────────────────────

def load_and_aggregate() -> pd.DataFrame:
    """
    共有データを読み込み、地点ごとに特徴量を時系列平均で集計する。

    Returns
    -------
    pd.DataFrame
        インデックスが location_id、列が FEATURE_COLS + place_type の地点集計DataFrame。
    """
    df = load_data()
    # 地点ごとに数値特徴量を平均集計
    agg = df.groupby("location_id")[FEATURE_COLS].mean()
    # 場所種別（最頻値）を付与
    place = df.groupby("location_id")["place_type"].agg(lambda x: x.mode()[0])
    agg["place_type"] = place
    return agg


def scale_features(agg: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """
    FEATURE_COLS を StandardScaler で標準化する。

    Parameters
    ----------
    agg : pd.DataFrame
        load_and_aggregate() の出力。

    Returns
    -------
    X_scaled : np.ndarray
        標準化済み特徴量行列 (n_locations × n_features)。
    scaler : StandardScaler
        フィット済みスケーラー（逆変換用）。
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(agg[FEATURE_COLS].values)
    return X_scaled, scaler


# ──────────────────────────────────────────────
# 2. エルボー法
# ──────────────────────────────────────────────

def compute_inertia(X: np.ndarray, k_range: range) -> list[float]:
    """
    各 k に対して KMeans を実行し、慣性（inertia_）を返す。

    Parameters
    ----------
    X : np.ndarray
        標準化済み特徴量行列。
    k_range : range
        試すクラスタ数の範囲。

    Returns
    -------
    list[float]
        k_range の各 k に対応する inertia のリスト。
    """
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)
    return inertias


def plot_elbow(k_range: range, inertias: list[float]) -> None:
    """
    エルボー法のプロットを表示する。

    Parameters
    ----------
    k_range : range
        クラスタ数の範囲。
    inertias : list[float]
        対応する慣性値のリスト。
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(k_range), inertias, marker="o", color="steelblue", linewidth=2)
    ax.axvline(x=K_BEST, color="tomato", linestyle="--", linewidth=1.5,
               label=f"選択した k={K_BEST}")
    ax.set_xlabel("クラスタ数 k")
    ax.set_ylabel("慣性（inertia）")
    ax.set_title("エルボー法：最適クラスタ数の選択")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "elbow_plot.png"),
                dpi=150, bbox_inches="tight")
    plt.show()
    print("[保存] elbow_plot.png")


# ──────────────────────────────────────────────
# 3. k-means クラスタリング
# ──────────────────────────────────────────────

def run_kmeans(X: np.ndarray, k: int) -> KMeans:
    """
    KMeans を実行してフィット済みモデルを返す。

    Parameters
    ----------
    X : np.ndarray
        標準化済み特徴量行列。
    k : int
        クラスタ数。

    Returns
    -------
    KMeans
        フィット済みの KMeans インスタンス。
    """
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    km.fit(X)
    return km


# ──────────────────────────────────────────────
# 4. PCA 散布図（クラスタ色分け）
# ──────────────────────────────────────────────

def plot_pca_scatter(X: np.ndarray, labels: np.ndarray, agg: pd.DataFrame) -> None:
    """
    PCA で 2 次元に削減し、クラスタ番号で色分けした散布図を表示する。

    Parameters
    ----------
    X : np.ndarray
        標準化済み特徴量行列。
    labels : np.ndarray
        各地点のクラスタラベル (shape: n_locations,)。
    agg : pd.DataFrame
        地点集計DataFrame（place_type 列を含む）。
    """
    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(X)

    ev = pca.explained_variance_ratio_
    cmap = matplotlib.colormaps["tab10"].resampled(K_BEST)
    place_markers = {
        "公園": "o", "駅前": "s", "商業施設": "^", "住宅地": "D", "オフィス街": "P"
    }

    fig, ax = plt.subplots(figsize=(8, 6))

    for pt, marker in place_markers.items():
        mask = agg["place_type"].values == pt
        sc = ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=labels[mask], cmap=cmap, vmin=-0.5, vmax=K_BEST - 0.5,
            marker=marker, s=80, alpha=0.85, edgecolors="white", linewidths=0.5,
            label=pt
        )

    # カラーバー（クラスタ番号）
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=-0.5, vmax=K_BEST - 0.5))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, ticks=range(K_BEST))
    cbar.set_label("クラスタ番号")

    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% 説明)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% 説明)")
    ax.set_title("PCA 散布図：k-means クラスタリング結果（k=5）")
    ax.legend(title="場所種別", loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "pca_scatter.png"),
                dpi=150, bbox_inches="tight")
    plt.show()
    print("[保存] pca_scatter.png")


# ──────────────────────────────────────────────
# 5. クラスタ重心のレーダーチャート
# ──────────────────────────────────────────────

def plot_radar_chart(km: KMeans, scaler: StandardScaler) -> None:
    """
    クラスタ重心を元のスケールに逆変換してレーダーチャートを描画する。

    Parameters
    ----------
    km : KMeans
        フィット済み KMeans モデル。
    scaler : StandardScaler
        load_and_aggregate() で使ったスケーラー。
    """
    # 重心を元スケールに戻す
    centers_orig = scaler.inverse_transform(km.cluster_centers_)
    # 0-1 に正規化（レーダー用）
    col_min = centers_orig.min(axis=0)
    col_max = centers_orig.max(axis=0)
    col_range = col_max - col_min
    col_range[col_range == 0] = 1  # ゼロ除算回避
    centers_norm = (centers_orig - col_min) / col_range

    n_features = len(FEATURE_LABELS)
    angles = np.linspace(0, 2 * np.pi, n_features, endpoint=False).tolist()
    angles += angles[:1]  # 閉じる

    cmap = matplotlib.colormaps["tab10"].resampled(K_BEST)
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for i, center in enumerate(centers_norm):
        values = center.tolist() + center[:1].tolist()
        ax.plot(angles, values, linewidth=2, label=f"クラスタ {i}", color=cmap(i))
        ax.fill(angles, values, alpha=0.08, color=cmap(i))

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(FEATURE_LABELS, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=7)
    ax.set_title("クラスタ重心のレーダーチャート\n（各軸は重心間の相対スケール）",
                 fontsize=12, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)
    fig.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "radar_chart.png"),
                dpi=150, bbox_inches="tight")
    plt.show()
    print("[保存] radar_chart.png")


# ──────────────────────────────────────────────
# 6. クラスタ構成サマリ表示
# ──────────────────────────────────────────────

def print_cluster_summary(agg: pd.DataFrame, labels: np.ndarray) -> None:
    """
    各クラスタに含まれる地点数・場所種別の内訳・特徴量平均を表示する。

    Parameters
    ----------
    agg : pd.DataFrame
        地点集計DataFrame。
    labels : np.ndarray
        クラスタラベル。
    """
    agg = agg.copy()
    agg["cluster"] = labels

    print("\n=== クラスタ構成サマリ ===")
    for c in sorted(agg["cluster"].unique()):
        subset = agg[agg["cluster"] == c]
        print(f"\n--- クラスタ {c} （地点数: {len(subset)}） ---")
        print("場所種別内訳:", subset["place_type"].value_counts().to_dict())
        print("特徴量平均:")
        print(subset[FEATURE_COLS].mean().round(2).to_string())


# ──────────────────────────────────────────────
# ヒント辞書
# ──────────────────────────────────────────────

HINTS = {
    1: [
        # L1: 方向性のみ
        "エルボープロットで慣性（inertia）の変化を観察し、減少が急激から緩やかに変わる「肘」の点を探してください。",
        # L2: 使うべきAPIや手順
        "KMeans(n_clusters=k, random_state=SEED, n_init=10) を実行した後、km.inertia_ に慣性値が格納されます。\n"
        "隣接する k 間の差分 diffs[i] = inertias[i] - inertias[i+1] を計算して、減少量が大きく下がる場所を探してください。\n肘がはっきりしない場合もあります。その場合はそのことを答えに書いてください。",
        # L3: コードの断片
        "inertias = compute_inertia(X_scaled, range(2, 11))\n"
        "diffs = [inertias[i] - inertias[i+1] for i in range(len(inertias)-1)]\n"
        "print('差分:', [f'{d:.1f}' for d in diffs])\n"
        "# 差分が大きく下がり始める k が「肘」の候補（k=2→3 の差分は最大になりやすいが、肘ではない）",
    ],
    2: [
        # L1: 方向性のみ
        "PCA は高次元データを低次元に圧縮しますが、その際に情報が失われます。説明分散比率が何%かを確認してください。",
        # L2: 使うべきAPIや手順
        "PCA(n_components=2) でフィット後、pca.explained_variance_ratio_ に各主成分の説明率（0〜1）が格納されます。\n"
        "合計が低い（例: 40%未満）場合、2次元散布図では大半の情報が失われていることを意味します。",
        # L3: コードの断片
        "pca = PCA(n_components=2, random_state=SEED)\n"
        "X_pca = pca.fit_transform(X_scaled)\n"
        "ev = pca.explained_variance_ratio_\n"
        "print(f'PC1: {ev[0]*100:.1f}%, PC2: {ev[1]*100:.1f}%, 合計: {sum(ev)*100:.1f}%')\n"
        "# 合計が低い場合はクラスタの分離が見えにくい可能性あり",
    ],
    3: [
        # L1: 方向性のみ
        "レーダーチャートの「幸福感」軸が高く、「ストレス」軸が低いクラスタを視覚的に特定し、そのクラスタ番号を確認してください。",
        # L2: 使うべきAPIや手順
        "km.cluster_centers_ にはスケーリング済みの重心が格納されています。\n"
        "scaler.inverse_transform(km.cluster_centers_) で元のスケールに戻し、\n"
        "各クラスタの happiness_score と stress_score の重心値を比較してください。",
        # L3: コードの断片
        "centers_orig = scaler.inverse_transform(km.cluster_centers_)\n"
        "centers_df = pd.DataFrame(centers_orig, columns=FEATURE_COLS)\n"
        "print(centers_df[['happiness_score', 'stress_score']].round(2))\n"
        "# happiness_score が高く stress_score が低い行インデックスがターゲットクラスタ",
    ],
    4: [
        # L1: 方向性のみ
        "K_BEST を変更して再実行し、クラスタの粒度がどのように変わるかを視覚的に比較してください。",
        # L2: 使うべきAPIや手順
        "ファイル冒頭の K_BEST = 5 を K_BEST = 3 に変えて python exercise.py を実行すると、\n"
        "エルボー・散布図・レーダーチャートがすべて k=3 で再生成されます。\n"
        "クラスタ数が少ないほど大括りな分類になり、政策立案の解釈が変わります。",
        # L3: コードの断片
        "# ファイル冒頭の定数を変更するだけ\n"
        "K_BEST = 3  # ← ここを変える\n"
        "# その後 python exercise.py を再実行\n"
        "# PCA散布図とレーダーチャートを k=5 の結果と並べて比較する",
    ],
    5: [
        # L1: 方向性のみ
        "地図表示には緯度・経度の列が必要です。load_data() の返り値から lat/lon を取得し、クラスタラベルと結合してください。",
        # L2: 使うべきAPIや手順
        "load_data() の DataFrame に latitude・longitude 列があれば、地点ごとの平均を groupby で取得します。\n"
        "その後 agg に merge し、folium.Map や plotly.express.scatter_map（旧 scatter_mapbox）に渡すことで地図上に色分け表示できます。",
        # L3: コードの断片
        "df = load_data()\n"
        "latlon = df.groupby('location_id')[['latitude', 'longitude']].mean()\n"
        "agg_map = agg.copy()\n"
        "agg_map['cluster'] = labels\n"
        "agg_map = agg_map.join(latlon)\n"
        "\n"
        "import plotly.express as px\n"
        "fig = px.scatter_map(\n"
        "    agg_map.reset_index(),\n"
        "    lat='latitude', lon='longitude',\n"
        "    color='cluster', hover_data=['place_type'],\n"
        "    map_style='open-street-map', zoom=11\n"
        ")\n"
        "fig.show()",
    ],
}


# ──────────────────────────────────────────────
# 自動チェック
# ──────────────────────────────────────────────

def build_checks(km=None, labels=None):
    """
    クラスタリング結果の自動チェックリストを返す。

    Parameters
    ----------
    km : KMeans, optional
        フィット済み KMeans インスタンス。
    labels : np.ndarray, optional
        クラスタラベル配列。

    Returns
    -------
    list of (str, bool, str)
        (説明, 合否, 失敗時アドバイス) のタプルリスト。
    """
    out_dir = os.path.dirname(__file__)
    checks = []

    # PNG ファイル存在チェック
    for fname in ["elbow_plot.png", "pca_scatter.png", "radar_chart.png"]:
        p = os.path.join(out_dir, fname)
        checks.append((
            f"{fname} が生成されている",
            os.path.isfile(p) and os.path.getsize(p) > 0,
            f"`python exercise.py` を実行して {fname} を生成してください",
        ))

    # クラスタ数チェック
    if km is not None:
        actual_k = km.n_clusters
        checks.append((
            f"クラスタ数が K_BEST={K_BEST} になっている（実際: {actual_k}）",
            actual_k == K_BEST,
            f"K_BEST={K_BEST} で KMeans を実行してください（現在: {actual_k}）",
        ))

    # ラベルの種類数チェック
    if labels is not None:
        unique_labels = len(set(labels))
        checks.append((
            f"ラベルの種類数が {K_BEST} になっている（実際: {unique_labels}）",
            unique_labels == K_BEST,
            f"クラスタラベルの種類が {K_BEST} であることを確認してください",
        ))

    # 慣性の正当性チェック（KMeans が正常にフィットされているか）
    if km is not None:
        checks.append((
            f"慣性（inertia）が正の値になっている（実際: {km.inertia_:.2f}）",
            km.inertia_ > 0,
            "KMeans.fit() が正常に完了しているか確認してください",
        ))

    return checks


# ──────────────────────────────────────────────
# 演習問題
# ──────────────────────────────────────────────

EXERCISES = """
============================================================
  演習問題（第07回）
============================================================

【問1】エルボープロットを見て、k=5 を採用した理由を説明してください。
       慣性の変化率（隣接する k 間の差分）を計算し、「肘」の位置を
       数値で確認してください。

【問2】PCA 散布図で、PC1・PC2 の説明分散比率を確認してください。
       2 成分合計の説明率が低い場合、散布図の解釈にどのような限界が
       生じますか？

【問3】レーダーチャートを見て、「幸福感が高くストレスが低い」クラスタを
       特定し、そのクラスタに多く含まれる場所種別を確認してください。
       なぜその種別が多いか、特徴量の観点から考察してください。

【問4】k を 3 に変えて再クラスタリングし、PCA 散布図とレーダーチャートを
       比較してください（K_BEST = 3 に変更して実行）。
       k=3 と k=5 では、どちらが都市政策の立案に有用だと思いますか？

【問5】クラスタリング結果を地図上にプロットするには何が必要ですか？
       agg DataFrame に latitude・longitude を付与し、
       folium または plotly.express.scatter_map で
       クラスタを色分けして地図に表示するコードを書いてください。
       （ヒント: load_data() で lat/lon を先に取得しておく）

============================================================
"""


# ──────────────────────────────────────────────
# メイン実行ブロック
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第07回 演習: k-means クラスタリングによる地点分類と可視化")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        print("=== 第07回 k-means クラスタリング ===\n")

        # 1. データ準備
        print("[1/5] データ読み込みと集計...")
        agg = load_and_aggregate()
        print(f"  地点数: {len(agg)}, 特徴量数: {len(FEATURE_COLS)}")

        # 2. 標準化
        print("[2/5] 標準化 (StandardScaler)...")
        X_scaled, scaler = scale_features(agg)

        # 3. エルボー法
        print("[3/5] エルボー法（k=2〜10）...")
        k_range = range(2, 11)
        inertias = compute_inertia(X_scaled, k_range)
        plot_elbow(k_range, inertias)

        # 慣性の差分（変化率）を表示
        diffs = [inertias[i] - inertias[i + 1] for i in range(len(inertias) - 1)]
        print("  慣性の差分（k間）:")
        for i, d in enumerate(diffs):
            print(f"    k={k_range[i]}→{k_range[i]+1}: 減少量 = {d:.1f}")

        # 4. k-means (k=K_BEST)
        print(f"\n[4/5] k-means クラスタリング（k={K_BEST}）...")
        km = run_kmeans(X_scaled, K_BEST)
        labels = km.labels_
        print(f"  慣性: {km.inertia_:.2f}")
        print_cluster_summary(agg, labels)

        # 5. 可視化
        print("\n[5/5] 可視化...")
        plot_pca_scatter(X_scaled, labels, agg)
        plot_radar_chart(km, scaler)

        # 演習問題表示
        print(EXERCISES)

        if args.check:
            run_checks(build_checks(km=km, labels=labels))

    except Exception as e:
        explain_error(e)
