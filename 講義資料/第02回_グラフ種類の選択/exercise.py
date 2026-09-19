"""
第02回: グラフ種類の選択
演習スクリプト

目標: データの種類・関係性・問いに応じて最適なグラフを選択できるようになる。

グラフ選択フロー (簡易):
  1. 何を見せたいか?
     - 分布 → ヒストグラム / 箱ひげ図
     - 比較 (カテゴリ) → 棒グラフ / 水平棒グラフ
     - 推移 (時系列) → 折れ線グラフ
     - 関係性 (2変数) → 散布図
     - 関係性 (多変数) → ヒートマップ (相関行列)
  2. データは量的 or 質的?
     - 量的 + 量的 → 散布図 / ヒートマップ
     - 質的 + 量的 → 棒グラフ / 箱ひげ図
  3. 比較対象の数は?
     - 少ない (2〜5) → 棒グラフ・折れ線
     - 多い (6+) → ヒートマップ・散布図

実行方法:
    cd 講義資料
    python 第02回_グラフ種類の選択/exercise.py
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# shared_data.py を含む講義資料ディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))
from shared_data import load_data

# ---------------------------------------------------------------------------
# ヒント辞書
# ---------------------------------------------------------------------------

HINTS = {
    1: [
        "シナリオAは時間の変化、BはグループごとのばらつきとC外れ値、Cは2変数の関係を見たいものです。\nそれぞれ「何を見せたいか」から考えてみましょう。",
        "A: 連続した時間軸上での変化 → 折れ線グラフ\n"
        "B: 複数グループの分布・外れ値比較 → 箱ひげ図\n"
        "C: 2つの量的変数の相関 → 散布図",
        "# シナリオA → 折れ線グラフ (plot_line 参照)\n"
        "# シナリオB → 箱ひげ図 (plot_boxplot 参照)\n"
        "# シナリオC → 散布図 (plot_scatter 参照)",
    ],
    2: [
        "棒グラフに「不確実性の幅」を追加したいときに使うパラメータを調べてみましょう。\n標準誤差は sem() で計算できます。",
        "ax.bar(..., yerr=sems, capsize=4) のように、yerr に標準誤差のシリーズを渡します。\nまず means と sems を groupby で計算してください。",
        "means = df.groupby('place_type')['happiness_score'].mean()\n"
        "sems  = df.groupby('place_type')['happiness_score'].sem()\n"
        "ax_ex2.bar(means.index, means.values, yerr=sems, capsize=4)",
    ],
    3: [
        "散布図で複数グループを色分けするには、グループごとにループして scatter を呼び出します。\n今の1色コードとloop版の構造の違いを比べてみましょう。",
        "place_type のユニーク値でループし、各グループのデータを絞り込んで scatter を呼びます。\n色は Okabe-Ito パレット [\"#E69F00\",\"#56B4E9\",\"#009E73\",\"#F0E442\",\"#0072B2\"] を使ってください。",
        "okabe = [\"#E69F00\", \"#56B4E9\", \"#009E73\", \"#F0E442\", \"#0072B2\"]\n"
        "for pt, c in zip(df['place_type'].unique(), okabe):\n"
        "    sub = df[df['place_type'] == pt]\n"
        "    ax_ex3.scatter(sub['green_ratio'], sub['happiness_score'],\n"
        "                   color=c, label=pt, alpha=0.3, s=15)",
    ],
    4: [
        "折れ線グラフは「連続した順序」を持つデータに使います。\n場所種別は連続していますか？それとも独立したカテゴリですか？",
        "場所種別は名義尺度（順序がない）なので、折れ線グラフは不適切です。\n棒グラフが適切です。ax.bar() に変更してください。",
        "# 折れ線グラフは不適切: 場所種別に順序・連続性がない\n"
        "# 棒グラフに変更する:\n"
        "ax_ex4.bar(means.index, means.values)\n"
        "ax_ex4.set_title('場所種別の平均幸福感スコア')",
    ],
    5: [
        "まず全8変数の相関行列を見て、happiness_score と stress_score と最も相関が強い変数を探しましょう。\nヒートマップの値の大きさ(絶対値)に着目してください。",
        "相関行列から happiness_score・stress_score と相関が高い変数を選びます。\nたとえば noise_level, green_ratio, sentiment_score などが候補です。\n4変数の中に happiness_score か stress_score を含めてください。",
        "selected_cols = [\"happiness_score\", \"stress_score\", \"noise_level\", \"green_ratio\"]\n"
        "# 理由: happiness/stressと相関が高い変数を選択\n"
        "corr_sub = df[selected_cols].corr()\n"
        "sns.heatmap(corr_sub, ax=ax_ex5, cmap='RdBu_r', center=0, annot=True, fmt='.2f', square=True)",
    ],
}

# 日本語フォント設定
matplotlib.rcParams["font.family"] = ["Hiragino Sans", "IPAGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# seaborn テーマ: 最小限の装飾
sns.set_theme(style="whitegrid", font_scale=0.9)


# ---------------------------------------------------------------------------
# データ準備
# ---------------------------------------------------------------------------

def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """演習で使う3種類の集計データを作成する。

    Parameters
    ----------
    df : pd.DataFrame
        load_data() が返す都市感情データ。

    Returns
    -------
    summary : pd.DataFrame
        場所種別 × 代表週の平均値 (棒グラフ・箱ひげ図用)。
    weekly : pd.DataFrame
        週次 × 場所種別の平均幸福感スコア (折れ線グラフ用)。
    corr : pd.DataFrame
        量的変数の相関行列 (ヒートマップ用)。
    """
    numeric_cols = [
        "temperature", "noise_level", "green_ratio", "crowd_density",
        "pm25", "happiness_score", "stress_score", "sentiment_score",
    ]

    summary = df.groupby("place_type")[numeric_cols].mean().reset_index()

    weekly = (
        df.groupby(["week", "place_type"])["happiness_score"]
        .mean()
        .reset_index()
    )

    corr = df[numeric_cols].corr()

    return summary, weekly, corr


# ---------------------------------------------------------------------------
# グラフ1: 棒グラフ — カテゴリ間の比較
# ---------------------------------------------------------------------------

def plot_bar(summary: pd.DataFrame, ax: plt.Axes) -> None:
    """場所種別ごとの平均幸福感スコアを棒グラフで表示する。

    【適用場面】 カテゴリ変数(名義尺度)に対して量的変数の平均/合計を比較するとき。
    【注意点】   カテゴリ数が多い(10超)場合は水平棒グラフのほうが読みやすい。
                 必ずY軸を0から始める。

    Parameters
    ----------
    summary : pd.DataFrame
        place_type と happiness_score を持つ集計済みデータ。
    ax : plt.Axes
        描画先の Axes。
    """
    colors = sns.color_palette("colorblind", n_colors=len(summary))
    bars = ax.bar(summary["place_type"], summary["happiness_score"],
                  color=colors, width=0.6)

    # 棒の上に値を表示
    for bar, val in zip(bars, summary["happiness_score"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 10)
    ax.set_title("棒グラフ: 場所種別×平均幸福感スコア\n(カテゴリ比較に最適)")
    ax.set_xlabel("場所種別")
    ax.set_ylabel("平均幸福感スコア")
    ax.tick_params(axis="x", rotation=20)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# グラフ2: 折れ線グラフ — 時系列の推移
# ---------------------------------------------------------------------------

def plot_line(weekly: pd.DataFrame, ax: plt.Axes) -> None:
    """場所種別ごとの幸福感スコアの週次推移を折れ線グラフで表示する。

    【適用場面】 連続した時間軸上での変化・トレンドを見るとき。
    【注意点】   カテゴリが多すぎると線が重なって読めなくなる。
                 5種別程度が上限の目安。

    Parameters
    ----------
    weekly : pd.DataFrame
        week, place_type, happiness_score を持つ集計済みデータ。
    ax : plt.Axes
        描画先の Axes。
    """
    palette = sns.color_palette("colorblind", n_colors=weekly["place_type"].nunique())
    place_types = weekly["place_type"].unique()

    for pt, color in zip(place_types, palette):
        sub = weekly[weekly["place_type"] == pt].sort_values("week")
        ax.plot(sub["week"], sub["happiness_score"],
                label=pt, color=color, linewidth=1.5, marker="o", markersize=3)

    ax.set_title("折れ線グラフ: 場所種別×週次幸福感スコア\n(時系列推移に最適)")
    ax.set_xlabel("週")
    ax.set_ylabel("平均幸福感スコア")
    ax.legend(fontsize=7, loc="lower right")
    ax.tick_params(axis="x", rotation=30)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# グラフ3: 散布図 — 2変数の関係性
# ---------------------------------------------------------------------------

def plot_scatter(df: pd.DataFrame, ax: plt.Axes) -> None:
    """騒音レベルと幸福感スコアの関係を散布図で表示する。

    【適用場面】 2つの量的変数の相関・パターン・外れ値を探索するとき。
    【注意点】   データ点が多い場合は透明度(alpha)を下げてオーバープロットを軽減する。
                 回帰直線を重ねると傾向が明確になる。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ。
    ax : plt.Axes
        描画先の Axes。
    """
    palette = sns.color_palette("colorblind", n_colors=df["place_type"].nunique())
    place_types = df["place_type"].unique()

    for pt, color in zip(place_types, palette):
        sub = df[df["place_type"] == pt].sample(50, random_state=42)
        ax.scatter(sub["noise_level"], sub["happiness_score"],
                   color=color, label=pt, alpha=0.5, s=20, edgecolors="none")

    # 全体の回帰直線 (numpy のみで実装)
    x = df["noise_level"].values
    y = df["happiness_score"].values
    coef = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, np.polyval(coef, x_line),
            color="black", linewidth=1.5, linestyle="--", label=f"回帰直線 (slope={coef[0]:.2f})")

    ax.set_title("散布図: 騒音レベル × 幸福感スコア\n(2変数の関係性に最適)")
    ax.set_xlabel("騒音レベル (dB)")
    ax.set_ylabel("幸福感スコア")
    ax.legend(fontsize=7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# グラフ4: ヒストグラム — 1変数の分布
# ---------------------------------------------------------------------------

def plot_histogram(df: pd.DataFrame, ax: plt.Axes) -> None:
    """幸福感スコアの分布をヒストグラムで表示する。

    【適用場面】 1つの量的変数の分布形状(正規・歪み・多峰性)を確認するとき。
    【注意点】   ビン幅(bins)の選択が重要。Sturges則やFD則を参考にする。
                 kde=True を重ねると分布の滑らかな推定が見やすくなる。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ。
    ax : plt.Axes
        描画先の Axes。
    """
    ax.hist(df["happiness_score"], bins=30, color="#56B4E9",
            edgecolor="white", linewidth=0.5, density=True, alpha=0.8)

    # KDE (カーネル密度推定) を手動で重ねる
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(df["happiness_score"])
    x_kde = np.linspace(df["happiness_score"].min(), df["happiness_score"].max(), 200)
    ax.plot(x_kde, kde(x_kde), color="#0072B2", linewidth=2, label="KDE")

    ax.axvline(df["happiness_score"].mean(), color="red", linestyle="--",
               linewidth=1.2, label=f"平均={df['happiness_score'].mean():.2f}")
    ax.set_title("ヒストグラム: 幸福感スコアの分布\n(1変数の分布確認に最適)")
    ax.set_xlabel("幸福感スコア")
    ax.set_ylabel("密度")
    ax.legend(fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# グラフ5: 箱ひげ図 — カテゴリ別分布の比較
# ---------------------------------------------------------------------------

def plot_boxplot(df: pd.DataFrame, ax: plt.Axes) -> None:
    """場所種別ごとのストレススコア分布を箱ひげ図で表示する。

    【適用場面】 複数グループの分布(中央値・四分位範囲・外れ値)を比較するとき。
    【注意点】   ヒストグラムより情報量は少ないが、グループ比較には優れる。
                 violin plot と組み合わせると分布形状も確認できる。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ。
    ax : plt.Axes
        描画先の Axes。
    """
    palette = sns.color_palette("colorblind", n_colors=df["place_type"].nunique())
    sns.boxplot(
        data=df, x="place_type", y="stress_score",
        palette=palette, ax=ax,
        order=["公園", "住宅地", "商業施設", "オフィス街", "駅前"],
        width=0.5, linewidth=1.0, fliersize=3,
    )
    ax.set_title("箱ひげ図: 場所種別×ストレススコア\n(グループ別分布比較に最適)")
    ax.set_xlabel("場所種別")
    ax.set_ylabel("ストレススコア")
    ax.tick_params(axis="x", rotation=20)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ---------------------------------------------------------------------------
# グラフ6: ヒートマップ — 多変数の相関
# ---------------------------------------------------------------------------

def plot_heatmap(corr: pd.DataFrame, ax: plt.Axes) -> None:
    """量的変数の相関行列をヒートマップで表示する。

    【適用場面】 多数の量的変数間の相関を一覧するとき。探索的分析の定番。
    【注意点】   相関係数はあくまで線形関係の強さ。非線形関係は散布図で確認する。
                 対角成分(自己相関=1.0)は情報量ゼロなので、annot=True のとき邪魔になりやすい。

    Parameters
    ----------
    corr : pd.DataFrame
        相関行列 (行・列ともに変数名)。
    ax : plt.Axes
        描画先の Axes。
    """
    # 列名を短縮 (表示用)
    rename_map = {
        "temperature": "気温",
        "noise_level": "騒音",
        "green_ratio": "緑化率",
        "crowd_density": "混雑度",
        "pm25": "PM2.5",
        "happiness_score": "幸福感",
        "stress_score": "ストレス",
        "sentiment_score": "感情極性",
    }
    corr_renamed = corr.rename(index=rename_map, columns=rename_map)

    sns.heatmap(
        corr_renamed, ax=ax,
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7},
        linewidths=0.3, square=True,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
    )
    ax.set_title("ヒートマップ: 量的変数の相関行列\n(多変数の関係一覧に最適)")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)


# ---------------------------------------------------------------------------
# 自動チェック
# ---------------------------------------------------------------------------

def build_checks(df):
    from layer1_helper import check_shape, check_columns
    numeric_cols = [
        "temperature", "noise_level", "green_ratio", "crowd_density",
        "pm25", "happiness_score", "stress_score", "sentiment_score",
    ]
    return [
        check_shape(df, 100),
        check_columns(df, ["place_type", "happiness_score", "stress_score",
                           "week", "noise_level", "green_ratio"], label="都市感情データ"),
        check_columns(df, numeric_cols, label="量的変数（相関行列用）"),
        (
            "place_type に5種類の場所種別がある",
            df["place_type"].nunique() == 5,
            "shared_data.py を再実行してデータを再生成してください",
        ),
        (
            "happiness_score が 0〜10 の範囲に収まっている",
            df["happiness_score"].between(0, 10).all(),
            "データに異常値が含まれています。load_data() の戻り値を確認してください",
        ),
        (
            "week 列が存在し欠損値がない",
            "week" in df.columns and df["week"].notna().all(),
            "week 列に問題があります。shared_data.py を確認してください",
        ),
    ]


# ---------------------------------------------------------------------------
# メイン実行
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第02回 演習: グラフ種類の選択（棒・折れ線・散布図・ヒストグラム・箱ひげ図・ヒートマップ）")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        print("データを読み込み中...")
        df = load_data()
        summary, weekly, corr = prepare_data(df)

        # 6種類のグラフを 2×3 グリッドで表示
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("第02回: グラフ種類の選択 — 6種類のグラフ一覧", fontsize=14, fontweight="bold")

        plot_bar(summary, axes[0, 0])
        plot_line(weekly, axes[0, 1])
        plot_scatter(df, axes[0, 2])
        plot_histogram(df, axes[1, 0])
        plot_boxplot(df, axes[1, 1])
        plot_heatmap(corr, axes[1, 2])

        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # =====================================================================
        # 演習問題 (グラフ選択の判断問題)
        # =====================================================================
        #
        # 【演習1】 適切なグラフ種類の選択
        # 以下のシナリオに最も適したグラフを、コメントとして記入してください。
        # 理由も1行で添えてください。
        #
        # シナリオA: pm25 (PM2.5) の値が、週ごとにどう変化しているかを確認したい。
        #   → 最適なグラフ: ___________
        #   → 理由: ___________
        #
        # シナリオB: 5種類の場所種別で、visit_count の分布の形状・ばらつき・外れ値を比較したい。
        #   → 最適なグラフ: ___________
        #   → 理由: ___________
        #
        # シナリオC: green_ratio と happiness_score の間に正の相関があるかを確認したい。
        #   → 最適なグラフ: ___________
        #   → 理由: ___________

        # 【演習2】 棒グラフの拡張: エラーバーの追加
        # 平均だけでなくばらつきも示すため、棒グラフにエラーバー(標準誤差)を追加してください。
        # ヒント: df.groupby("place_type")["happiness_score"].sem() で標準誤差を計算できます。
        #
        # fig_ex2, ax_ex2 = plt.subplots(figsize=(7, 4))
        # means = df.groupby("place_type")["happiness_score"].mean()
        # sems  = df.groupby("place_type")["happiness_score"].sem()   # 標準誤差
        # # YOUR CODE HERE
        # # ax_ex2.bar(..., yerr=sems, capsize=4) のように yerr を指定してください
        # plt.tight_layout()

        # 【演習3】 散布図への色分け追加
        # 下記の散布図コードでは全データを1色で描いています。
        # place_type によって色を変えた散布図に書き直してください。
        # Okabe-Ito パレットを使用すること。
        #
        # fig_ex3, ax_ex3 = plt.subplots(figsize=(6, 5))
        # ax_ex3.scatter(df["green_ratio"], df["happiness_score"],
        #                color="blue", alpha=0.3, s=15)   # ← 色分けに改善する
        # ax_ex3.set_xlabel("緑化率")
        # ax_ex3.set_ylabel("幸福感スコア")
        # # YOUR CODE HERE
        # plt.tight_layout()

        # 【演習4】 折れ線グラフ → 棒グラフへの置き換えと判断
        # 以下は「場所種別の平均幸福感スコア」を折れ線グラフで描いたコードです。
        # このデータに折れ線グラフは適切か/不適切か、理由を答えてください。
        # さらに、適切なグラフに書き直してください。
        #
        # fig_ex4, ax_ex4 = plt.subplots(figsize=(6, 4))
        # means = summary.set_index("place_type")["happiness_score"]
        # ax_ex4.plot(means.index, means.values, marker="o")   # ← 適切かどうか判断する
        # ax_ex4.set_title("場所種別の平均幸福感スコア")
        # # コメントに判断理由を記入してください
        # # YOUR CODE HERE
        # plt.tight_layout()

        # 【演習5】 ヒートマップの列選択
        # 現在の相関行列は全8変数を使っています。
        # happiness_score と stress_score に特に関連が深い変数を 4 つ選び、
        # その 4 変数だけの相関行列ヒートマップを描いてください。
        # 選んだ理由もコメントで説明してください。
        #
        # selected_cols = [...]  # 4列を選ぶ
        # # YOUR CODE HERE (理由: ...)
        # corr_sub = df[selected_cols].corr()
        # fig_ex5, ax_ex5 = plt.subplots(figsize=(5, 4))
        # sns.heatmap(corr_sub, ax=ax_ex5, cmap="RdBu_r", center=0,
        #             annot=True, fmt=".2f", square=True)
        # plt.tight_layout()

        if args.check:
            run_checks(build_checks(df))

        print("グラフを表示します。ウィンドウを閉じると終了します。")
        plt.show()
    except Exception as e:
        explain_error(e)
