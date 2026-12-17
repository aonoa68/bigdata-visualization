"""
第5回 演習スクリプト: PCAによる次元削減と可視化
=====================================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香

目標:
  - 7次元の地点特徴量を PCA で 2 次元に圧縮する
  - PC1/PC2 散布図（place_type で色分け）で地点の分布を把握する
  - 寄与率・累積寄与率から「何次元で情報の何%を保持できるか」を読む
  - 固有値・固有ベクトルを確認し、主成分の意味を考察する
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

matplotlib.rcParams["font.family"] = "Hiragino Sans"  # macOS 日本語フォント
matplotlib.rcParams["axes.unicode_minus"] = False

# ── shared_data のパスを解決 ──────────────────────────────────────────────────
# このスクリプト: 講義資料/第05回_.../exercise.py
# shared_data.py: 講義資料/shared_data.py  (2階層上)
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

# 場所種別ごとの色
PLACE_COLORS = {
    "公園":     "#2ca02c",
    "駅前":     "#d62728",
    "商業施設": "#ff7f0e",
    "住宅地":   "#1f77b4",
    "オフィス街": "#9467bd",
}


# ── データ準備 ────────────────────────────────────────────────────────────────

def load_location_features() -> tuple[pd.DataFrame, pd.Series]:
    """
    週次データを地点ごとに全期間で平均し、特徴量行列と場所種別ラベルを返す。

    Returns
    -------
    X_df : pd.DataFrame
        shape (n_locations, n_features)。行インデックスは location_id。
    place_type : pd.Series
        各地点の場所種別（文字列）。
    """
    df = load_data()
    # 数値列の週平均（場所種別は集計から除く）
    agg_num = df.groupby("location_id")[FEATURES].mean()
    agg_cat = df.groupby("location_id")["place_type"].first()
    return agg_num, agg_cat


def standardize(X_df: pd.DataFrame) -> np.ndarray:
    """
    StandardScaler で標準化し numpy 配列を返す。

    Parameters
    ----------
    X_df : pd.DataFrame
        生の特徴量行列。

    Returns
    -------
    X_scaled : np.ndarray
        平均 0、標準偏差 1 に変換済みの配列。
    """
    scaler = StandardScaler()
    return scaler.fit_transform(X_df)


def run_pca(X_scaled: np.ndarray, n_components: int = 7) -> PCA:
    """
    PCA を実行してフィット済みオブジェクトを返す。

    Parameters
    ----------
    X_scaled : np.ndarray
        標準化済み特徴量行列。
    n_components : int
        抽出する主成分の数（デフォルトは全特徴量数）。

    Returns
    -------
    pca : sklearn.decomposition.PCA
        フィット済み PCA オブジェクト。
    """
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_scaled)
    return pca


# ── 可視化 ────────────────────────────────────────────────────────────────────

def plot_pca_scatter(
    pca: PCA,
    X_scaled: np.ndarray,
    place_type: pd.Series,
) -> None:
    """
    PC1/PC2 散布図を描画する（場所種別で色分け）。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA オブジェクト。
    X_scaled : np.ndarray
        標準化済み特徴量行列。
    place_type : pd.Series
        各地点の場所種別ラベル。
    """
    scores = pca.transform(X_scaled)
    pc1_var = pca.explained_variance_ratio_[0] * 100
    pc2_var = pca.explained_variance_ratio_[1] * 100

    fig, ax = plt.subplots(figsize=(8, 6))

    for pt, color in PLACE_COLORS.items():
        mask = place_type.values == pt
        ax.scatter(
            scores[mask, 0],
            scores[mask, 1],
            c=color,
            label=pt,
            s=80,
            alpha=0.8,
            edgecolors="white",
            linewidths=0.5,
        )

    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.axvline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_xlabel(f"PC1（寄与率 {pc1_var:.1f}%）", fontsize=12)
    ax.set_ylabel(f"PC2（寄与率 {pc2_var:.1f}%）", fontsize=12)
    ax.set_title("PCA スコアプロット（地点 × 場所種別）", fontsize=14)
    ax.legend(title="場所種別", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.savefig("pca_scatter.png", dpi=150)
    print("pca_scatter.png を保存しました。")
    plt.show()


def plot_explained_variance(pca: PCA) -> None:
    """
    寄与率と累積寄与率の棒グラフを描画する。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA オブジェクト。
    """
    n = len(pca.explained_variance_ratio_)
    labels = [f"PC{i+1}" for i in range(n)]
    ev = pca.explained_variance_ratio_ * 100
    cumev = np.cumsum(ev)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, ev, color="#4c9be8", alpha=0.85, label="個別寄与率")
    ax2 = ax.twinx()
    ax2.plot(labels, cumev, color="#e84c4c", marker="o", linewidth=2, label="累積寄与率")
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("累積寄与率（%）", fontsize=11)
    ax2.axhline(80, color="#e84c4c", linewidth=0.8, linestyle="--", alpha=0.5)
    ax2.text(n - 0.5, 81, "80%", color="#e84c4c", fontsize=9)

    # 各バーに数値を表示
    for bar, val in zip(bars, ev):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xlabel("主成分", fontsize=12)
    ax.set_ylabel("個別寄与率（%）", fontsize=11)
    ax.set_title("主成分ごとの寄与率・累積寄与率", fontsize=14)

    # 凡例を統合
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=10)

    fig.tight_layout()
    plt.savefig("pca_explained_variance.png", dpi=150)
    print("pca_explained_variance.png を保存しました。")
    plt.show()


def print_pca_summary(pca: PCA, feature_names: list[str]) -> None:
    """
    固有値・寄与率・固有ベクトル（ローディング行列）をコンソールに表示する。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA オブジェクト。
    feature_names : list[str]
        元変数名のリスト（列順）。
    """
    print("\n" + "=" * 60)
    print("PCA 結果サマリー")
    print("=" * 60)

    print("\n【固有値と寄与率】")
    print(f"{'主成分':<6} {'固有値':>8} {'寄与率':>8} {'累積寄与率':>10}")
    print("-" * 36)
    cumvar = 0.0
    for i, (ev, evr) in enumerate(
        zip(pca.explained_variance_, pca.explained_variance_ratio_)
    ):
        cumvar += evr * 100
        print(f"PC{i+1:<4} {ev:>8.3f} {evr*100:>7.1f}% {cumvar:>9.1f}%")

    print("\n【固有ベクトル（ローディング行列）】")
    labels_jp = [FEATURE_LABELS_JP[f] for f in feature_names]
    header = f"{'変数':<12}" + "".join(f"  PC{i+1:>5}" for i in range(pca.n_components_))
    print(header)
    print("-" * (12 + 8 * pca.n_components_))
    for j, (fn, jp) in enumerate(zip(feature_names, labels_jp)):
        row = f"{jp:<12}" + "".join(
            f"  {pca.components_[i, j]:>+6.3f}" for i in range(pca.n_components_)
        )
        print(row)
    print("=" * 60 + "\n")


# ── ヒント辞書 ────────────────────────────────────────────────────────────────

HINTS = {
    1: [
        # L1: 方向性
        "寄与率グラフの累積寄与率曲線が80%を超える点に注目してください。\n"
        "何本目の主成分でその閾値を超えるかを読み取ることが目標です。",
        # L2: 使うべきAPIや手順
        "pca.explained_variance_ratio_ に各主成分の寄与率が配列で入っています。\n"
        "np.cumsum() で累積寄与率を計算し、80% を超える最初のインデックスを探してください。\n"
        "plot_explained_variance() の出力グラフを見ながら確認するのが分かりやすいです。",
        # L3: コードの断片
        "cumvar = np.cumsum(pca.explained_variance_ratio_ * 100)\n"
        "n_80 = int(np.argmax(cumvar >= 80)) + 1  # 80%を超える最初の成分番号\n"
        "print(f'80%以上を保持するのに必要な主成分数: {n_80}')",
    ],
    2: [
        # L1: 方向性
        "print_pca_summary() が出力する「固有ベクトル（ローディング行列）」の表で、\n"
        "PC1 列の絶対値が最も大きい行が「PC1 への寄与が最も強い変数」です。",
        # L2: 使うべきAPIや手順
        "pca.components_ の形状は (n_components, n_features) です。\n"
        "pca.components_[0] が PC1 の固有ベクトル（各特徴量のローディング）です。\n"
        "np.argsort(np.abs(...)) で絶対値の大きい順にインデックスを並べ替えられます。",
        # L3: コードの断片
        "pc1_loadings = pca.components_[0]  # shape: (n_features,)\n"
        "top2_idx = np.argsort(np.abs(pc1_loadings))[::-1][:2]\n"
        "for i in top2_idx:\n"
        "    print(f'{FEATURES[i]}: {pc1_loadings[i]:+.3f}')",
    ],
    3: [
        # L1: 方向性
        "pca_scatter.png の散布図で「公園」と「オフィス街」のクラスターを見つけ、\n"
        "それらが横方向（PC1）に分かれているか、縦方向（PC2）に分かれているかを確認してください。",
        # L2: 使うべきAPIや手順
        "pca.transform(X_scaled) でスコア行列（shape: n_locations × n_components）を得られます。\n"
        "place_type == '公園' / 'オフィス街' のマスクでスコアを取り出し、\n"
        "PC1 と PC2 の平均値を比較すると分離方向が分かります。",
        # L3: コードの断片
        "scores = pca.transform(X_scaled)\n"
        "for pt in ['公園', 'オフィス街']:\n"
        "    mask = place_type.values == pt\n"
        "    print(f'{pt}: PC1 平均={scores[mask, 0].mean():.2f}, '\n"
        "          f'PC2 平均={scores[mask, 1].mean():.2f}')",
    ],
    4: [
        # L1: 方向性
        "StandardScaler を使わない場合、分散（バラつき）が大きい変数が PC1 を支配します。\n"
        "各特徴量の単位・スケールの違いに着目してください。",
        # L2: 使うべきAPIや手順
        "standardize() を呼ばずに X_df.values をそのまま run_pca() に渡すだけで試せます。\n"
        "X_df.std() で各列の標準偏差を確認し、最も大きい列を探してください。\n"
        "noise_level は dB 単位で他より桁が大きい可能性があります。",
        # L3: コードの断片
        "# 標準化なしで PCA を実行する比較実験\n"
        "X_raw = X_df.values\n"
        "pca_raw = run_pca(X_raw, n_components=len(FEATURES))\n"
        "print('各列の標準偏差:', X_df.std().to_dict())\n"
        "print_pca_summary(pca_raw, FEATURES)",
    ],
    5: [
        # L1: 方向性
        "FEATURES リストから 'stress_score' を除いて再実行することで、\n"
        "その変数が PCA の構造にどれだけ影響しているかを比較できます。",
        # L2: 使うべきAPIや手順
        "FEATURES_NEW = [f for f in FEATURES if f != 'stress_score'] として\n"
        "新しい特徴量リストを作り、load_location_features() / standardize() / run_pca() を\n"
        "同じ手順で再実行してください。\n"
        "happiness_score と stress_score の相関は pca.components_ の符号に現れます。",
        # L3: コードの断片
        "FEATURES_NEW = [f for f in FEATURES if f != 'stress_score']\n"
        "X_df2 = X_df[FEATURES_NEW]\n"
        "X_scaled2 = standardize(X_df2)\n"
        "pca2 = run_pca(X_scaled2, n_components=len(FEATURES_NEW))\n"
        "plot_pca_scatter(pca2, X_scaled2, place_type)\n"
        "print_pca_summary(pca2, FEATURES_NEW)",
    ],
}


# ── 自動チェック ──────────────────────────────────────────────────────────────

def build_checks(pca: PCA, X_df: pd.DataFrame) -> list:
    """
    演習の自動チェックリストを返す。

    Parameters
    ----------
    pca : PCA
        フィット済み PCA オブジェクト。
    X_df : pd.DataFrame
        地点集計済み特徴量行列。

    Returns
    -------
    checks : list of (str, bool, str)
        (説明, 合否, 失敗時アドバイス) のリスト。
    """
    out_dir = Path(__file__).parent

    # 寄与率の合計が 100% に近いか（丸め誤差 0.1% 以内）
    total_ev = pca.explained_variance_ratio_.sum() * 100
    ev_ok = abs(total_ev - 100.0) < 0.1

    # 成分数が特徴量数と一致しているか
    n_comp_ok = pca.n_components_ == len(FEATURES)

    # 固有値がすべて非負か
    eigenvalues_ok = bool(np.all(pca.explained_variance_ >= 0))

    # PC1 の寄与率が PC2 より大きいか（降順になっているか）
    pc1_gt_pc2 = pca.explained_variance_ratio_[0] > pca.explained_variance_ratio_[1]

    # 2次元で累積寄与率が 50% 以上あるか
    cum2 = pca.explained_variance_ratio_[:2].sum() * 100
    cum2_ok = cum2 >= 50.0

    # 出力 PNG ファイルの存在
    scatter_exists = (out_dir / "pca_scatter.png").exists() and \
                     (out_dir / "pca_scatter.png").stat().st_size > 0
    ev_plot_exists = (out_dir / "pca_explained_variance.png").exists() and \
                     (out_dir / "pca_explained_variance.png").stat().st_size > 0

    # DataFrame の行数チェック
    rows_ok = len(X_df) >= 5

    return [
        (
            "PCA の寄与率合計が 100% になっている",
            ev_ok,
            f"現在の合計: {total_ev:.2f}%。n_components を特徴量数に合わせてください",
        ),
        (
            f"主成分数が特徴量数 ({len(FEATURES)}) と一致している",
            n_comp_ok,
            f"現在 {pca.n_components_} 成分。run_pca(n_components=len(FEATURES)) を確認してください",
        ),
        (
            "固有値がすべて非負である",
            eigenvalues_ok,
            "負の固有値が含まれています。標準化後の行列を PCA に渡しているか確認してください",
        ),
        (
            "PC1 の寄与率 > PC2 の寄与率（降順になっている）",
            pc1_gt_pc2,
            "主成分が寄与率の降順に並んでいません。sklearn.decomposition.PCA を使っているか確認してください",
        ),
        (
            f"PC1+PC2 の累積寄与率が 50% 以上（現在 {cum2:.1f}%）",
            cum2_ok,
            "データのばらつきが分散しすぎています。特徴量の前処理（標準化）を確認してください",
        ),
        (
            "pca_scatter.png が生成されている",
            scatter_exists,
            "plot_pca_scatter() を実行して pca_scatter.png を生成してください",
        ),
        (
            "pca_explained_variance.png が生成されている",
            ev_plot_exists,
            "plot_explained_variance() を実行して pca_explained_variance.png を生成してください",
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

    parser = make_parser("第05回 演習: PCAによる次元削減と可視化")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        _sys.exit(0)

    try:
        # ① データ読み込みと地点集計
        print("データを読み込み中...")
        X_df, place_type = load_location_features()
        print(f"地点数: {len(X_df)}、特徴量数: {len(FEATURES)}")

        # ② 標準化
        X_scaled = standardize(X_df)

        # ③ PCA 実行
        pca = run_pca(X_scaled, n_components=len(FEATURES))

        # ④ 結果をコンソール表示
        print_pca_summary(pca, FEATURES)

        # ⑤ 可視化
        plot_explained_variance(pca)
        plot_pca_scatter(pca, X_scaled, place_type)

        print("演習スクリプトの実行が完了しました。")

        if args.check:
            run_checks(build_checks(pca, X_df))

    except Exception as e:
        explain_error(e)


# =============================================================================
# 演習問題（第5回）
# =============================================================================
# 【問1】 寄与率と次元削減の判断
#   pca_explained_variance.png を見て、「情報の80%以上を保持するには
#   最低何次元まで削減できるか？」を答えなさい。また、その判断基準を
#   ひとことで説明しなさい。
#
# 【問2】 固有ベクトルの解釈
#   print_pca_summary の出力を確認し、PC1 で絶対値が最も大きいローディングを
#   持つ変数を2つ答えなさい。PC1 はどのような「軸」を表していると解釈できるか？
#
# 【問3】 散布図の読み方
#   pca_scatter.png で「公園」と「オフィス街」の地点群はどの方向に
#   分離しているか（PC1 方向か PC2 方向か）を答え、その理由を
#   固有ベクトルと結びつけて説明しなさい。
#
# 【問4】 標準化の必要性
#   StandardScaler を使わずに（生データのまま）PCA を実行した場合、
#   どの変数が PC1 に最も大きく影響すると予想されるか？
#   理由とともに答えなさい。（ヒント: noise_level の単位は dB）
#   コードを修正して実際に確認してみよう。
#
# 【問5】 応用課題
#   特徴量セットから stress_score を除いて PCA を再実行し、
#   scatter plot の地点分布がどう変化するかを観察しなさい。
#   happiness_score と stress_score は PCA においてどのような関係にあると
#   考えられるか説明しなさい。
# =============================================================================
