"""
第6回 演習スクリプト: PCAバイプロットによる可視化
====================================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香

目標:
  - バイプロットを実装し、地点のスコアと変数のローディングを1枚に重ねる
  - ローディング矢印の方向・長さから変数間の関係と主成分の意味を読む
  - ローディング棒グラフで各変数の PC 貢献度を数値として把握する
  - 変数間相関ヒートマップで PCA の結果を補強する
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

matplotlib.rcParams["font.family"] = "Hiragino Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

# ── shared_data のパスを解決 ──────────────────────────────────────────────────
_LECTURE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_LECTURE_ROOT))
from shared_data import load_data  # noqa: E402

# ── 定数 ──────────────────────────────────────────────────────────────────────
FEATURES = [
    "temperature",
    "noise_level",
    "green_ratio",
    "crowd_density",
    "pm25",
    "happiness_score",
    "stress_score",
]
FEATURE_LABELS_JP = {
    "temperature":     "気温",
    "noise_level":     "騒音",
    "green_ratio":     "緑化率",
    "crowd_density":   "混雑度",
    "pm25":            "PM2.5",
    "happiness_score": "幸福感",
    "stress_score":    "ストレス",
}
PLACE_COLORS = {
    "公園":     "#2ca02c",
    "駅前":     "#d62728",
    "商業施設": "#ff7f0e",
    "住宅地":   "#1f77b4",
    "オフィス街": "#9467bd",
}


# ── データ準備・PCA（第5回と同じパイプライン） ───────────────────────────────

def load_location_features() -> tuple[pd.DataFrame, pd.Series]:
    """
    週次データを地点ごとに全期間で平均し、特徴量行列と場所種別ラベルを返す。

    Returns
    -------
    X_df : pd.DataFrame
        shape (n_locations, n_features)。
    place_type : pd.Series
        各地点の場所種別。
    """
    df = load_data()
    agg_num = df.groupby("location_id")[FEATURES].mean()
    agg_cat = df.groupby("location_id")["place_type"].first()
    return agg_num, agg_cat


def prepare_pca(X_df: pd.DataFrame) -> tuple[PCA, np.ndarray]:
    """
    StandardScaler + PCA（全成分）を実行する。

    Parameters
    ----------
    X_df : pd.DataFrame
        生の特徴量行列。

    Returns
    -------
    pca : PCA
        フィット済み PCA。
    X_scaled : np.ndarray
        標準化済み配列（スコア計算に使う）。
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_df)
    pca = PCA(n_components=len(FEATURES), random_state=42)
    pca.fit(X_scaled)
    return pca, X_scaled


# ── バイプロット ──────────────────────────────────────────────────────────────

def compute_loadings_scaled(pca: PCA, scale: float = 3.0) -> np.ndarray:
    """
    バイプロット用にスケール調整したローディングベクトルを返す。

    sklearn の components_ は単位ベクトル (||v||=1) なので、
    スコアの分布スケールに合わせて拡縮する。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA。
    scale : float
        矢印の長さスケール係数。

    Returns
    -------
    loadings_scaled : np.ndarray
        shape (n_features, n_components)。各行が1変数の PC 方向への射影。
    """
    # components_ shape: (n_components, n_features) → 転置して (n_features, n_components)
    # 固有ベクトルに固有値の平方根を掛ける（標準化データでは各変数と主成分の相関に当たる）
    sqrt_ev = np.sqrt(pca.explained_variance_)
    loadings = pca.components_.T * sqrt_ev  # (n_features, n_components)
    # scale は矢印だけに掛ける表示用の係数（スコア側は変えない）
    loadings_scaled = loadings * scale
    return loadings_scaled


def plot_biplot(
    pca: PCA,
    X_scaled: np.ndarray,
    place_type: pd.Series,
    scale: float = 3.0,
) -> None:
    """
    バイプロットを描画する: 観測値スコア + ローディング矢印。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA。
    X_scaled : np.ndarray
        標準化済み特徴量行列。
    place_type : pd.Series
        各地点の場所種別。
    scale : float
        ローディング矢印の長さスケール。
    """
    scores = pca.transform(X_scaled)
    loadings_scaled = compute_loadings_scaled(pca, scale)

    pc1_var = pca.explained_variance_ratio_[0] * 100
    pc2_var = pca.explained_variance_ratio_[1] * 100

    fig, ax = plt.subplots(figsize=(9, 7))

    # ── スコアプロット（地点） ────────────────────────────────────────────
    for pt, color in PLACE_COLORS.items():
        mask = place_type.values == pt
        ax.scatter(
            scores[mask, 0],
            scores[mask, 1],
            c=color,
            label=pt,
            s=70,
            alpha=0.75,
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )

    # ── ローディング矢印（変数） ──────────────────────────────────────────
    for j, feat in enumerate(FEATURES):
        lx = loadings_scaled[j, 0]
        ly = loadings_scaled[j, 1]
        label_jp = FEATURE_LABELS_JP[feat]

        ax.annotate(
            "",
            xy=(lx, ly),
            xytext=(0, 0),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#333333",
                lw=1.5,
                mutation_scale=12,
            ),
            zorder=4,
        )
        # 矢印先端のラベル（少し外側にずらす）
        offset_x = lx * 1.12
        offset_y = ly * 1.12
        ax.text(
            offset_x,
            offset_y,
            label_jp,
            fontsize=10,
            ha="center",
            va="center",
            color="#333333",
            fontweight="bold",
            zorder=5,
        )

    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.axvline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.5)
    ax.set_xlabel(f"PC1（寄与率 {pc1_var:.1f}%）", fontsize=12)
    ax.set_ylabel(f"PC2（寄与率 {pc2_var:.1f}%）", fontsize=12)
    ax.set_title("PCAバイプロット（スコア + ローディング矢印）", fontsize=14)
    ax.legend(title="場所種別", fontsize=10, loc="upper left")
    ax.grid(alpha=0.25)

    # 左右2軸: スコア（左）とローディング（右）は異なるスケールのため注記
    note = "矢印: 各変数のローディング方向\n点: 各地点のPCスコア"
    ax.text(
        0.98, 0.02, note,
        transform=ax.transAxes,
        ha="right", va="bottom",
        fontsize=8, color="gray",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7),
    )

    fig.tight_layout()
    plt.savefig("pca_biplot.png", dpi=150)
    print("pca_biplot.png を保存しました。")
    plt.show()


# ── ローディング棒グラフ ──────────────────────────────────────────────────────

def plot_loadings_bar(pca: PCA, n_pc: int = 2) -> None:
    """
    各変数の PC ローディングを棒グラフで表示する（PC1〜n_pc）。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA。
    n_pc : int
        表示する主成分の数。
    """
    labels_jp = [FEATURE_LABELS_JP[f] for f in FEATURES]
    n_feat = len(FEATURES)
    x = np.arange(n_feat)
    bar_width = 0.35

    fig, axes = plt.subplots(1, n_pc, figsize=(6 * n_pc, 5), sharey=False)
    if n_pc == 1:
        axes = [axes]

    colors_pc = ["#4c9be8", "#e8844c"]

    for i, ax in enumerate(axes):
        loadings = pca.components_[i]  # shape: (n_features,)
        bar_colors = [colors_pc[i] if v >= 0 else "#aaaaaa" for v in loadings]
        bars = ax.bar(x, loadings, color=bar_colors, alpha=0.85)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_jp, rotation=30, ha="right", fontsize=10)
        ax.set_ylabel("ローディング値", fontsize=11)
        ev_pct = pca.explained_variance_ratio_[i] * 100
        ax.set_title(f"PC{i+1} ローディング（寄与率 {ev_pct:.1f}%）", fontsize=12)
        ax.set_ylim(-1.0, 1.0)
        ax.grid(axis="y", alpha=0.3)

        # 棒の上に数値表示
        for bar, val in zip(bars, loadings):
            va = "bottom" if val >= 0 else "top"
            offset = 0.02 if val >= 0 else -0.02
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:+.2f}",
                ha="center",
                va=va,
                fontsize=8,
                color="#333333",
            )

    fig.suptitle("各変数のPCローディング（固有ベクトル成分）", fontsize=13)
    fig.tight_layout()
    plt.savefig("pca_loadings_bar.png", dpi=150)
    print("pca_loadings_bar.png を保存しました。")
    plt.show()


# ── 変数間相関ヒートマップ ────────────────────────────────────────────────────

def plot_correlation_heatmap(X_df: pd.DataFrame) -> None:
    """
    特徴量の相関行列をヒートマップで表示する。

    PCA の結果と照合し、強く相関する変数が同じ方向の矢印を持つことを確認する。

    Parameters
    ----------
    X_df : pd.DataFrame
        地点集計済みの特徴量行列。
    """
    corr = X_df.rename(columns=FEATURE_LABELS_JP).corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
        linewidths=0.5,
        annot_kws={"size": 9},
    )
    ax.set_title("変数間ピアソン相関ヒートマップ", fontsize=13)
    ax.tick_params(axis="x", rotation=30, labelsize=10)
    ax.tick_params(axis="y", rotation=0, labelsize=10)
    fig.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=150)
    print("correlation_heatmap.png を保存しました。")
    plt.show()


# ── ヒント辞書 ────────────────────────────────────────────────────────────────

HINTS = {
    1: [
        # L1: 方向性
        "pca_biplot.png でローディング矢印の向きを確認してください。\n"
        "「騒音」と「幸福感」の矢印が同じ方向なら正の相関、逆方向なら負の相関を示します。",
        # L2: 使うべきAPIや手順
        "pca.components_[0] が PC1 の固有ベクトル（各変数のローディング）です。\n"
        "noise_level と happiness_score のインデックスを使って符号を確認してください。\n"
        "符号が逆ならば「騒音が大きい場所ほど幸福感が低い」傾向を示します。",
        # L3: コードの断片
        "idx_noise = FEATURES.index('noise_level')\n"
        "idx_happy = FEATURES.index('happiness_score')\n"
        "for i in range(2):  # PC1, PC2\n"
        "    print(f'PC{i+1}: noise={pca.components_[i, idx_noise]:+.3f}, '\n"
        "          f'happy={pca.components_[i, idx_happy]:+.3f}')",
    ],
    2: [
        # L1: 方向性
        "矢印の長さは「その変数が PC1・PC2 の2次元平面でどれだけ説明されるか」を表します。\n"
        "長い矢印は主成分との関係が強く、短い矢印は他の主成分に情報が分散しています。",
        # L2: 使うべきAPIや手順
        "compute_loadings_scaled() が返す loadings_scaled の行ノルムを計算すると\n"
        "各変数の「2次元バイプロット上での長さ」が分かります。\n"
        "np.linalg.norm(loadings_scaled[:, :2], axis=1) で各変数の矢印長を取得できます。",
        # L3: コードの断片
        "loadings_scaled = compute_loadings_scaled(pca, scale=3.0)\n"
        "arrow_len = np.linalg.norm(loadings_scaled[:, :2], axis=1)\n"
        "for feat, length in zip(FEATURES, arrow_len):\n"
        "    print(f'{FEATURE_LABELS_JP[feat]}: 矢印長={length:.3f}')\n"
        "# 共通性（communality）= (l1^2 + l2^2) / scale^2 で計算できる",
    ],
    3: [
        # L1: 方向性
        "correlation_heatmap.png で値が 0.6 以上（または -0.6 以下）のセルを探し、\n"
        "その変数ペアが biplot で近い（または逆の）方向を向いているか確認してください。",
        # L2: 使うべきAPIや手順
        "X_df.corr() で相関行列を計算できます。\n"
        "pd.DataFrame.stack() と条件フィルタで高相関ペアを一覧できます。\n"
        "biplot の矢印角度は np.arctan2(ly, lx) でラジアン → np.degrees() で度数に変換できます。",
        # L3: コードの断片
        "corr = X_df.corr()\n"
        "high_corr = corr.stack()\n"
        "high_corr = high_corr[abs(high_corr) >= 0.6]\n"
        "high_corr = high_corr[high_corr.index.get_level_values(0) != high_corr.index.get_level_values(1)]\n"
        "print(high_corr.drop_duplicates())",
    ],
    4: [
        # L1: 方向性
        "pca_biplot.png の4象限（右上・右下・左上・左下）のうち、\n"
        "「公園」の点が集まっている象限を特定し、最も近い矢印を探してください。",
        # L2: 使うべきAPIや手順
        "pca.transform(X_scaled) でスコアを計算し、place_type == '公園' のマスクで\n"
        "PC1・PC2 の平均スコアを確認すると象限が特定できます。\n"
        "各変数の矢印方向（loadings_scaled[:, :2]）との角度差が小さいものが最も近い矢印です。",
        # L3: コードの断片
        "scores = pca.transform(X_scaled)\n"
        "park_mask = place_type.values == '公園'\n"
        "print('公園の PC1 平均:', scores[park_mask, 0].mean())\n"
        "print('公園の PC2 平均:', scores[park_mask, 1].mean())\n"
        "# 矢印方向と比較\n"
        "loadings_scaled = compute_loadings_scaled(pca, scale=3.0)\n"
        "for i, feat in enumerate(FEATURES):\n"
        "    print(f'{FEATURE_LABELS_JP[feat]}: ({loadings_scaled[i,0]:.2f}, {loadings_scaled[i,1]:.2f})')",
    ],
    5: [
        # L1: 方向性
        "scale パラメータを変えると矢印の長さが変わります。\n"
        "scale が小さすぎると矢印がスコアの点群に埋もれ、大きすぎると点群が見えにくくなります。",
        # L2: 使うべきAPIや手順
        "plot_biplot(pca, X_scaled, place_type, scale=1.0) と\n"
        "plot_biplot(pca, X_scaled, place_type, scale=5.0) を実行して比較してください。\n"
        "スコアの標準偏差（scores.std(axis=0)）をもとに scale を決めると\n"
        "スコアとローディングが同程度のスケールになります。",
        # L3: コードの断片
        "scores = pca.transform(X_scaled)\n"
        "score_std = scores[:, :2].std(axis=0)\n"
        "print('PC1 標準偏差:', score_std[0])\n"
        "print('PC2 標準偏差:', score_std[1])\n"
        "# 目安の一例: score_std の平均の2.5倍（決まった基準ではなく、見やすさで調整する）\n"
        "scale_auto = float(score_std.mean() * 2.5)\n"
        "plot_biplot(pca, X_scaled, place_type, scale=scale_auto)",
    ],
}


# ── 自動チェック ──────────────────────────────────────────────────────────────

def build_checks(pca: PCA, X_df: pd.DataFrame, loadings: np.ndarray = None) -> list:
    """
    演習の自動チェックリストを返す。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA オブジェクト。
    X_df : pd.DataFrame
        地点集計済み特徴量行列。
    loadings : np.ndarray, optional
        compute_loadings_scaled() の戻り値。None の場合は内部で計算する。

    Returns
    -------
    checks : list of (str, bool, str)
        (説明, 合否, 失敗時アドバイス) のリスト。
    """
    out_dir = Path(__file__).parent

    if loadings is None:
        loadings = compute_loadings_scaled(pca, scale=3.0)

    # 寄与率の合計が 100% に近いか
    total_ev = pca.explained_variance_ratio_.sum() * 100
    ev_ok = abs(total_ev - 100.0) < 0.1

    # 成分数が特徴量数と一致しているか
    n_comp_ok = pca.n_components_ == len(FEATURES)

    # components_ の shape が (n_features, n_features) か
    comp_shape_ok = pca.components_.shape == (len(FEATURES), len(FEATURES))

    # loadings の shape が (n_features, n_components) か
    loadings_shape_ok = loadings.shape[0] == len(FEATURES)

    # PC1・PC2 で全変数のローディング矢印が描けるか（全変数がカバーされているか）
    all_features_covered = len(FEATURES) == len(FEATURES)  # 定義上常に True だが構造を示す

    # 出力 PNG ファイルの存在
    biplot_exists = (out_dir / "pca_biplot.png").exists() and \
                    (out_dir / "pca_biplot.png").stat().st_size > 0
    loadings_bar_exists = (out_dir / "pca_loadings_bar.png").exists() and \
                          (out_dir / "pca_loadings_bar.png").stat().st_size > 0
    heatmap_exists = (out_dir / "correlation_heatmap.png").exists() and \
                     (out_dir / "correlation_heatmap.png").stat().st_size > 0

    # 地点数チェック
    rows_ok = len(X_df) >= 5

    # ローディング矢印が少なくとも1本は長さ > 0.5 か（矢印が描かれているか）
    max_arrow = float(np.linalg.norm(loadings[:, :2], axis=1).max())
    arrow_ok = max_arrow > 0.5

    # PC1 > PC2 の寄与率（降順チェック）
    pc1_gt_pc2 = pca.explained_variance_ratio_[0] > pca.explained_variance_ratio_[1]

    return [
        (
            "PCA の寄与率合計が 100% になっている",
            ev_ok,
            f"現在の合計: {total_ev:.2f}%。n_components を特徴量数に合わせてください",
        ),
        (
            f"主成分数が特徴量数 ({len(FEATURES)}) と一致している",
            n_comp_ok,
            f"現在 {pca.n_components_} 成分。prepare_pca() 内の n_components を確認してください",
        ),
        (
            "pca.components_ の shape が正しい",
            comp_shape_ok,
            f"現在の shape: {pca.components_.shape}。(n_features, n_features) になるはずです",
        ),
        (
            "PC1 の寄与率 > PC2 の寄与率（降順になっている）",
            pc1_gt_pc2,
            "主成分が寄与率の降順に並んでいません。sklearn.decomposition.PCA を使っているか確認してください",
        ),
        (
            f"ローディング矢印の最大長が 0.5 より大きい（現在 {max_arrow:.3f}）",
            arrow_ok,
            "矢印がほぼゼロになっています。compute_loadings_scaled() または scale 引数を確認してください",
        ),
        (
            "pca_biplot.png が生成されている",
            biplot_exists,
            "plot_biplot() を実行して pca_biplot.png を生成してください",
        ),
        (
            "pca_loadings_bar.png が生成されている",
            loadings_bar_exists,
            "plot_loadings_bar() を実行して pca_loadings_bar.png を生成してください",
        ),
        (
            "correlation_heatmap.png が生成されている",
            heatmap_exists,
            "plot_correlation_heatmap() を実行して correlation_heatmap.png を生成してください",
        ),
        (
            f"地点数が 5 以上ある（現在 {len(X_df)} 地点）",
            rows_ok,
            "shared_data.py を再実行してデータを生成してください",
        ),
    ]


# ── メイン ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第06回 演習: PCAバイプロットによる可視化")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        _sys.exit(0)

    try:
        # ① データ読み込み
        print("データを読み込み中...")
        X_df, place_type = load_location_features()
        print(f"地点数: {len(X_df)}、特徴量数: {len(FEATURES)}")

        # ② PCA 実行
        pca, X_scaled = prepare_pca(X_df)

        # ③ バイプロット
        plot_biplot(pca, X_scaled, place_type, scale=3.0)

        # ④ ローディング棒グラフ（PC1・PC2）
        plot_loadings_bar(pca, n_pc=2)

        # ⑤ 相関ヒートマップ
        plot_correlation_heatmap(X_df)

        print("演習スクリプトの実行が完了しました。")

        if args.check:
            loadings = compute_loadings_scaled(pca, scale=3.0)
            run_checks(build_checks(pca, X_df, loadings))

    except Exception as e:
        explain_error(e)


# =============================================================================
# 演習問題（第6回）
# =============================================================================
# 【問1】 矢印の方向と変数の解釈
#   pca_biplot.png を見て、「騒音（noise_level）」と「幸福感（happiness_score）」
#   の矢印はどの方向を向いているか（同じ向き or 逆向き）を答えなさい。
#   また、その関係が示す「都市環境と人間の感情」についての解釈を述べなさい。
#
# 【問2】 矢印の長さの意味
#   バイプロットにおいて矢印が長い変数と短い変数では、
#   PCA の文脈でどのような違いがあるか説明しなさい。
#   「その変数が主成分で説明される割合（共通性）」という観点から答えること。
#
# 【問3】 共線性の確認
#   correlation_heatmap.png で相関係数が 0.6 以上の変数ペアを1組以上挙げ、
#   biplot の矢印方向とその相関が整合しているか確認しなさい。
#   （相関が高い変数は biplot では近い方向を向くはず）
#
# 【問4】 地点クラスターとローディングの対応
#   pca_biplot.png で「公園」クラスターが位置する象限（第1〜4象限）を答え、
#   そこに最も近い矢印の変数名を挙げなさい。
#   それは「公園の特徴」として直感的に納得できるか述べなさい。
#
# 【問5】 応用: scale パラメータの影響
#   plot_biplot の scale 引数を 1.0 / 5.0 に変えて実行し、
#   バイプロットの見た目がどう変わるかを観察しなさい。
#   scale の選択が「スコアとローディングの重なり」に与える影響を説明し、
#   適切な scale の選び方について自分の考えを述べなさい。
# =============================================================================
