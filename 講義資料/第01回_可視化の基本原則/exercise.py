"""
第01回: 可視化の基本原則
演習スクリプト

目標: 誤読を生まないグラフの要件を理解し、悪い例と良い例を対比して説明できるようにする。

実行方法:
    cd 講義資料
    python 第01回_可視化の基本原則/exercise.py
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# shared_data.py を含む講義資料ディレクトリをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))
from shared_data import load_data

# ---------------------------------------------------------------------------
# ヒント辞書
# ---------------------------------------------------------------------------

HINTS = {
    1: [
        "Y軸の範囲はどこかで設定されているはずです。そのメソッドを探してみましょう。",
        "ax.set_ylim(下限, 上限) を使います。スコアの定義域は 0〜10 です。\nタイトルは ax.set_title(\"文字列\") で変更できます。",
        "ax_ex1.set_ylim(0, 10)\nax_ex1.set_title(\"修正後: Y軸0始まり\")",
    ],
    2: [
        "色のリストをどこか1か所変えるだけで済みます。Okabe-Ito パレットの16進数コードを探してみましょう。",
        "good_palette = [\"#E69F00\", \"#56B4E9\", \"#009E73\", \"#F0E442\", \"#0072B2\"] と定義し、\nscatter の color=bad_palette を color=good_palette に差し替えます。",
        "good_palette = [\"#E69F00\", \"#56B4E9\", \"#009E73\", \"#F0E442\", \"#0072B2\"]\n# for の中の color=bad_palette を color=good_palette に変更する",
    ],
    3: [
        "グラフの外枠（spines）に関係するメソッドを探してみましょう。上辺と右辺を消します。",
        "ax.spines[\"上辺の名前\"].set_visible(False) を使います。\nmatplotlib での上辺は \"top\"、右辺は \"right\" です。",
        "ax_ex3.spines[\"top\"].set_visible(False)\nax_ex3.spines[\"right\"].set_visible(False)",
    ],
    4: [
        "Lie Factor = グラフ上での見かけの変化量の比 / 実際の値の比 で計算します。\nまず「見かけの比」と「実際の比」を別々に計算してみましょう。",
        "グラフ上の比: Y軸が 5.0〜8.0 のとき、公園(7.0)と駅前(5.8)の棒の高さ(ピクセル相当)の比を計算します。\n実際の比: 7.0 / 5.8 を計算します。",
        "apparent_ratio = (7.0 - 5.0) / (5.8 - 5.0)  # Y軸5.0起点での棒の高さ比\nactual_ratio   = 7.0 / 5.8                          # 実際の値の比\nlie_factor     = apparent_ratio / actual_ratio",
    ],
    5: [
        "グリッドを完全に消す必要はありません。y軸方向だけを薄くすれば、データ-インク比が上がります。\nまず既存の grid() 呼び出しをどう変えるか考えましょう。",
        "ax.grid(False) で既存のグリッドを消してから、\nax.yaxis.grid(True, color=\"lightgray\", linewidth=0.5) でy軸補助線だけを追加します。",
        "ax_ex5.grid(False)\nax_ex5.yaxis.grid(True, color=\"lightgray\", linewidth=0.5, linestyle=\"--\")",
    ],
}

# 日本語フォント設定（macOS: Hiragino, Linux: IPAGothic をフォールバック）
matplotlib.rcParams["font.family"] = ["Hiragino Sans", "IPAGothic", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# データ準備
# ---------------------------------------------------------------------------

def prepare_summary(df: pd.DataFrame) -> pd.DataFrame:
    """場所種別ごとの平均幸福感スコアを集計する。

    Parameters
    ----------
    df : pd.DataFrame
        load_data() が返す都市感情データ。

    Returns
    -------
    pd.DataFrame
        columns = [place_type, happiness_score]
    """
    return (
        df.groupby("place_type")["happiness_score"]
        .mean()
        .reset_index()
        .sort_values("happiness_score")
    )


# ---------------------------------------------------------------------------
# 例1: Y軸の切り取り (Lie Factor に直結する典型的ミス)
# ---------------------------------------------------------------------------

def plot_axis_truncation(summary: pd.DataFrame, ax_bad: plt.Axes, ax_good: plt.Axes) -> None:
    """Y軸を切り取った場合(悪い例)と0始まりの場合(良い例)を対比する。

    Parameters
    ----------
    summary : pd.DataFrame
        place_type と happiness_score を持つ集計済みデータ。
    ax_bad : plt.Axes
        悪い例を描画する Axes。
    ax_good : plt.Axes
        良い例を描画する Axes。
    """
    colors = ["#e07b54", "#e0a654", "#8bc34a", "#4caf8b", "#4a90d9"]

    # --- 悪い例: Y軸を 5.0 から開始 ---
    ax_bad.bar(summary["place_type"], summary["happiness_score"], color=colors)
    ax_bad.set_ylim(5.0, 8.0)  # ← 差を誇張している
    ax_bad.set_title("悪い例: Y軸を5.0から開始\n(差が実際より大きく見える)", color="red")
    ax_bad.set_ylabel("平均幸福感スコア")
    ax_bad.tick_params(axis="x", rotation=30)

    # --- 良い例: Y軸を 0 から開始 ---
    ax_good.bar(summary["place_type"], summary["happiness_score"], color=colors)
    ax_good.set_ylim(0, 10)    # ← スコアの定義域 (0-10) に合わせる
    ax_good.set_title("良い例: Y軸を0から開始\n(差の実際の大きさが伝わる)", color="green")
    ax_good.set_ylabel("平均幸福感スコア")
    ax_good.tick_params(axis="x", rotation=30)
    # 参照線を引いて視覚補助
    ax_good.axhline(y=5, color="gray", linestyle="--", linewidth=0.8, label="中間値=5")
    ax_good.legend(fontsize=8)


# ---------------------------------------------------------------------------
# 例2: 3Dグラフの誤用 (奥行きが比率を歪める)
# ---------------------------------------------------------------------------

def plot_3d_misuse(summary: pd.DataFrame, fig: plt.Figure,
                   pos_bad: int, pos_good: int) -> None:
    """3D棒グラフ(悪い例)と2D棒グラフ(良い例)を対比する。

    matplotlibの3D棒グラフは奥行きによって高さが視覚的に歪む。
    ここでは簡略化のため、手動で「ずれた」印象を演出した2Dを並べて説明する。

    Parameters
    ----------
    summary : pd.DataFrame
        place_type と happiness_score を持つ集計済みデータ。
    fig : plt.Figure
        サブプロット親 Figure。
    pos_bad : int
        悪い例のサブプロット番号。
    pos_good : int
        良い例のサブプロット番号。
    """
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    labels = summary["place_type"].tolist()
    values = summary["happiness_score"].tolist()
    x_pos = np.arange(len(labels))

    # --- 悪い例: 3D棒グラフ ---
    ax3d = fig.add_subplot(pos_bad, projection="3d")
    ax3d.bar3d(x_pos, np.zeros(len(x_pos)), np.zeros(len(x_pos)),
               0.5, 0.5, values, color="#e07b54", alpha=0.8)
    ax3d.set_xticks(x_pos + 0.25)
    ax3d.set_xticklabels(labels, rotation=20, ha="right", fontsize=7)
    ax3d.set_title("悪い例: 3D棒グラフ\n(奥行きで高さが歪んで見える)", color="red", pad=10)
    ax3d.set_zlabel("幸福感スコア")

    # --- 良い例: シンプルな2D水平棒グラフ ---
    ax2d = fig.add_subplot(pos_good)
    ax2d.barh(labels, values, color="#4a90d9")
    ax2d.set_xlim(0, 10)
    ax2d.set_xlabel("平均幸福感スコア")
    ax2d.set_title("良い例: 2D水平棒グラフ\n(値の大小を正確に読み取れる)", color="green")
    ax2d.axvline(x=5, color="gray", linestyle="--", linewidth=0.8)


# ---------------------------------------------------------------------------
# 例3: 色使いの問題 (色覚多様性への配慮)
# ---------------------------------------------------------------------------

def plot_color_issue(df: pd.DataFrame, ax_bad: plt.Axes, ax_good: plt.Axes) -> None:
    """赤・緑の対比(悪い例)と色覚多様性に配慮したパレット(良い例)を示す。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ。
    ax_bad : plt.Axes
        悪い例を描画する Axes。
    ax_good : plt.Axes
        良い例を描画する Axes。
    """
    # 場所種別を色で区別した散布図 (noise_level vs happiness_score)
    place_types = df["place_type"].unique()

    # 悪い例: 赤・緑を使う (P型/D型色覚では判別しにくい)
    bad_colors = ["red", "green", "blue", "orange", "purple"]
    for pt, c in zip(place_types, bad_colors):
        sub = df[df["place_type"] == pt].sample(40, random_state=0)
        ax_bad.scatter(sub["noise_level"], sub["happiness_score"],
                       color=c, label=pt, alpha=0.6, s=20)
    ax_bad.set_title("悪い例: 赤・緑の対比\n(色覚多様性に非配慮)", color="red")
    ax_bad.set_xlabel("騒音レベル (dB)")
    ax_bad.set_ylabel("幸福感スコア")
    ax_bad.legend(fontsize=7)

    # 良い例: Okabe-Ito パレット (色覚多様性対応の定番)
    okabe_ito = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2"]
    for pt, c in zip(place_types, okabe_ito):
        sub = df[df["place_type"] == pt].sample(40, random_state=0)
        ax_good.scatter(sub["noise_level"], sub["happiness_score"],
                        color=c, label=pt, alpha=0.6, s=20)
    ax_good.set_title("良い例: Okabe-Itoパレット\n(色覚多様性に配慮)", color="green")
    ax_good.set_xlabel("騒音レベル (dB)")
    ax_good.set_ylabel("幸福感スコア")
    ax_good.legend(fontsize=7)


# ---------------------------------------------------------------------------
# 例4: チャートジャンク (不要な装飾がデータを隠す)
# ---------------------------------------------------------------------------

def plot_chart_junk(df: pd.DataFrame, ax_bad: plt.Axes, ax_good: plt.Axes) -> None:
    """チャートジャンクが多い例(悪い)と最小限の装飾の例(良い)を対比する。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ。
    ax_bad : plt.Axes
        悪い例を描画する Axes。
    ax_good : plt.Axes
        良い例を描画する Axes。
    """
    weekly_mean = df.groupby("week")["happiness_score"].mean()
    x = np.arange(len(weekly_mean))
    y = weekly_mean.values

    # --- 悪い例: グリッド線過多・枠線・塗りつぶし背景・冗長な凡例 ---
    ax_bad.set_facecolor("#d0d0d0")        # グレー背景
    ax_bad.plot(x, y, color="red", linewidth=3, label="幸福感スコア（週次平均）")
    ax_bad.fill_between(x, y, alpha=0.4, color="red")
    ax_bad.grid(True, which="both", color="white", linewidth=1.5)  # グリッド線が多すぎる
    for spine in ax_bad.spines.values():
        spine.set_linewidth(2)
    ax_bad.legend(loc="lower right", frameon=True, fancybox=True, shadow=True)
    ax_bad.set_title("悪い例: チャートジャンク過多\n(装飾がデータを隠す)", color="red")
    ax_bad.set_xlabel("週")
    ax_bad.set_ylabel("スコア")

    # --- 良い例: 最小限の装飾 (データ-インク比を高める) ---
    ax_good.plot(x, y, color="#0072B2", linewidth=1.5)
    ax_good.set_title("良い例: 最小限の装飾\n(データ-インク比が高い)", color="green")
    ax_good.set_xlabel("週")
    ax_good.set_ylabel("平均幸福感スコア")
    # 上・右の枠線を削除 (Tufte スタイル)
    ax_good.spines["top"].set_visible(False)
    ax_good.spines["right"].set_visible(False)
    ax_good.yaxis.set_major_locator(mticker.MaxNLocator(5))


# ---------------------------------------------------------------------------
# 自動チェック
# ---------------------------------------------------------------------------

def build_checks(df):
    from layer1_helper import check_shape, check_columns
    return [
        check_shape(df, 100),
        check_columns(df, ["place_type", "happiness_score", "noise_level",
                           "stress_score", "week"], label="都市感情データ"),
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
            "noise_level 列に欠損値がない",
            df["noise_level"].notna().all(),
            "noise_level に NaN が含まれています。shared_data.py を確認してください",
        ),
    ]


# ---------------------------------------------------------------------------
# メイン実行
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第01回 演習: 可視化の基本原則・チャートジャンク・Lie Factor・データ-インク比")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        print("データを読み込み中...")
        df = load_data()
        summary = prepare_summary(df)

        # =====================================================================
        # セクション1: Y軸の切り取り
        # =====================================================================
        fig1, (ax_bad1, ax_good1) = plt.subplots(1, 2, figsize=(12, 5))
        fig1.suptitle("【例1】Y軸の切り取りによる誤読", fontsize=13, fontweight="bold")
        plot_axis_truncation(summary, ax_bad1, ax_good1)
        plt.tight_layout()

        # =====================================================================
        # セクション2: 3Dグラフの誤用
        # =====================================================================
        fig2 = plt.figure(figsize=(12, 5))
        fig2.suptitle("【例2】3Dグラフの誤用", fontsize=13, fontweight="bold")
        plot_3d_misuse(summary, fig2, 121, 122)
        plt.tight_layout()

        # =====================================================================
        # セクション3: 色使いの問題
        # =====================================================================
        fig3, (ax_bad3, ax_good3) = plt.subplots(1, 2, figsize=(12, 5))
        fig3.suptitle("【例3】色使いと色覚多様性への配慮", fontsize=13, fontweight="bold")
        plot_color_issue(df, ax_bad3, ax_good3)
        plt.tight_layout()

        # =====================================================================
        # セクション4: チャートジャンク
        # =====================================================================
        fig4, (ax_bad4, ax_good4) = plt.subplots(1, 2, figsize=(12, 5))
        fig4.suptitle("【例4】チャートジャンクとデータ-インク比", fontsize=13, fontweight="bold")
        plot_chart_junk(df, ax_bad4, ax_good4)
        plt.tight_layout()

        # =====================================================================
        # 演習問題
        # =====================================================================
        #
        # 【演習1】 Y軸の切り取り修正
        # 下のコードは Y軸を 4.0 から開始しています。
        # ax_ex1 の ylim を変更して、スコアの定義域 (0〜10) に合わせてください。
        # また、タイトルを「修正後: Y軸0始まり」に書き換えてください。
        #
        # fig_ex1, ax_ex1 = plt.subplots(figsize=(6, 4))
        # ax_ex1.bar(summary["place_type"], summary["happiness_score"])
        # ax_ex1.set_ylim(4.0, 8.0)   # ← ここを修正する
        # ax_ex1.set_title("修正前: Y軸が4.0始まり")
        # # YOUR CODE HERE
        # plt.tight_layout()

        # 【演習2】 色覚多様性対応パレットへの置き換え
        # 以下の scatter plot では place_type を色で区別していますが、
        # 色リストが ["red", "green", "blue", "cyan", "magenta"] になっています。
        # Okabe-Ito パレット ["#E69F00","#56B4E9","#009E73","#F0E442","#0072B2"]
        # に差し替えてください。
        #
        # bad_palette = ["red", "green", "blue", "cyan", "magenta"]
        # # YOUR CODE HERE (good_palette = ...)
        # fig_ex2, ax_ex2 = plt.subplots(figsize=(6, 4))
        # for pt, c in zip(df["place_type"].unique(), bad_palette):  # ← bad_palette を good_palette に変更
        #     sub = df[df["place_type"] == pt].sample(30, random_state=0)
        #     ax_ex2.scatter(sub["noise_level"], sub["happiness_score"], color=c, label=pt, alpha=0.6)
        # ax_ex2.legend()
        # plt.tight_layout()

        # 【演習3】 上・右の枠線を非表示にする (Tufte スタイル)
        # ax_ex3 の上辺・右辺の spines を visible=False に設定してください。
        #
        # fig_ex3, ax_ex3 = plt.subplots(figsize=(6, 4))
        # weekly = df.groupby("week")["stress_score"].mean()
        # ax_ex3.plot(range(len(weekly)), weekly.values)
        # ax_ex3.set_title("週次平均ストレススコア")
        # # YOUR CODE HERE
        # plt.tight_layout()

        # 【演習4】 Lie Factor の計算
        # グラフ上で測定した「見かけの変化量」と「実際の変化量」から Lie Factor を計算してください。
        # 公園の幸福感スコア: 約 7.0
        # 駅前の幸福感スコア: 約 5.8
        #
        # Y軸を 5.0〜8.0 に切り取ったとき:
        #   グラフ上の棒の高さ比 = (7.0 - 5.0) / (5.8 - 5.0) = ?
        #   実際の値の比         = 7.0 / 5.8 = ?
        #   Lie Factor           = グラフ上の比 / 実際の比 = ?
        #
        # park_score = 7.0
        # station_score = 5.8
        # # YOUR CODE HERE (lie_factor = ...)
        # print(f"Lie Factor: {lie_factor:.2f}")

        # 【演習5】 データ-インク比の改善
        # 以下のグラフにはグリッド線が追加されています。
        # grid() を削除または最小化し、代わりに y軸方向の補助線だけを薄いグレーで追加してください。
        # 参考: ax.yaxis.grid(True, color="lightgray", linewidth=0.5)
        #
        # fig_ex5, ax_ex5 = plt.subplots(figsize=(6, 4))
        # ax_ex5.bar(summary["place_type"], summary["happiness_score"])
        # ax_ex5.grid(True)  # ← これを改善する
        # ax_ex5.set_title("演習5: データ-インク比の改善")
        # # YOUR CODE HERE
        # plt.tight_layout()

        if args.check:
            run_checks(build_checks(df))

        print("グラフを表示します。ウィンドウを閉じると終了します。")
        plt.show()
    except Exception as e:
        explain_error(e)
