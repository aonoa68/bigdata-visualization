"""
第14回 演習: データストーリーテリング
======================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香

テーマ: データストーリーテリングの手法により、
        ダッシュボードから得られる洞察を効果的に伝達する

実行方法:
    python exercise.py

出力:
    report.png  ... 起承転結構造の4パネルレポート図
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy import stats
from pathlib import Path

# 日本語フォント設定（macOS / 環境によって変更してください）
matplotlib.rcParams["font.family"] = "Hiragino Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

# レポート全体のフォントサイズ設定
matplotlib.rcParams.update({
    "axes.titlesize":  13,
    "axes.labelsize":  11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})

# ─────────────────────────────────────────────
# 0. データ読み込み（shared_data がなければサンプル生成）
# ─────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """shared_data.py があればそこから、なければサンプルデータを生成して返す。"""
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from shared_data import load_data as _load
        return _load()
    except ImportError:
        return _generate_sample_data()


def _generate_sample_data() -> pd.DataFrame:
    """shared_data.py が利用できない場合のフォールバック用サンプルデータ生成。"""
    rng = np.random.default_rng(seed=42)
    n_locations = 50
    n_weeks = 24
    place_types = ["公園", "駅前", "商業施設", "住宅地", "オフィス街"]
    base_happiness = {"公園": 7.2, "駅前": 5.8, "商業施設": 6.5, "住宅地": 6.8, "オフィス街": 5.5}
    base_green = {"公園": 0.70, "駅前": 0.10, "商業施設": 0.05, "住宅地": 0.35, "オフィス街": 0.08}
    base_stress = {"公園": 3.1, "駅前": 6.5, "商業施設": 5.0, "住宅地": 3.8, "オフィス街": 7.0}

    rows = []
    pt_list = rng.choice(place_types, size=n_locations)
    weeks = pd.date_range("2024-04-01", periods=n_weeks, freq="W-MON")
    for loc_id, pt in enumerate(pt_list, 1):
        for t, week in enumerate(weeks):
            season = np.sin(2 * np.pi * t / 52)
            green = float(np.clip(base_green[pt] + 0.05 * season + rng.normal(0, 0.03), 0, 1))
            happiness = float(np.clip(
                base_happiness[pt] + 1.5 * green + 0.05 * (12 + 12 * season - 15) + rng.normal(0, 0.5),
                0, 10
            ))
            stress = float(np.clip(base_stress[pt] - 0.8 * green + rng.normal(0, 0.5), 0, 10))
            rows.append({
                "location_id": loc_id,
                "place_type": pt,
                "week": week,
                "temperature": round(12 + 12 * season + rng.normal(0, 2), 1),
                "noise_level": round({"公園": 45, "駅前": 75, "商業施設": 65, "住宅地": 40, "オフィス街": 60}[pt] + rng.normal(0, 3), 1),
                "green_ratio": round(green, 3),
                "crowd_density": round(float(np.clip(rng.normal(0.5, 0.2), 0, 1)), 3),
                "pm25": round(float(np.clip(12 + rng.normal(0, 3), 0, 50)), 1),
                "happiness_score": round(happiness, 2),
                "stress_score": round(stress, 2),
                "sentiment_score": round(float(np.clip((happiness - stress) / 10, -1, 1)), 3),
                "visit_count": int(np.clip(rng.normal(200, 60), 0, None)),
            })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────
# 1. パネル別データ集計関数
# ─────────────────────────────────────────────

def aggregate_by_place(df: pd.DataFrame) -> pd.DataFrame:
    """場所種別ごとの幸福感スコアを集計する（パネル1・4用）。"""
    return df.groupby("place_type")["happiness_score"].agg(
        median="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)
    ).reset_index()


def aggregate_green_happiness(df: pd.DataFrame) -> pd.DataFrame:
    """地点別の緑化率平均と幸福感平均を集計する（パネル2用）。"""
    return df.groupby(["location_id", "place_type"]).agg(
        green_ratio=("green_ratio", "mean"),
        happiness_score=("happiness_score", "mean"),
    ).reset_index()


def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """週次・場所種別ごとの平均幸福感スコアを集計する（パネル3用）。"""
    return df.groupby(["week", "place_type"])["happiness_score"].mean().reset_index()


def compute_priority_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """
    改善優先度スコアを算出し、上位10地点を返す（パネル4用）。

    優先度 = (全地点の中央値 - 地点の平均幸福感) × (来訪者数平均 / 100)
    → 幸福感が低く、かつ利用者が多い地点を優先

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ

    Returns
    -------
    pd.DataFrame
        location_id, place_type, happiness_mean, visit_mean, priority_score
    """
    loc_agg = df.groupby(["location_id", "place_type"]).agg(
        happiness_mean=("happiness_score", "mean"),
        visit_mean=("visit_count", "mean"),
    ).reset_index()

    global_median = loc_agg["happiness_mean"].median()
    loc_agg["priority_score"] = (
        (global_median - loc_agg["happiness_mean"]) * (loc_agg["visit_mean"] / 100)
    )
    return loc_agg.sort_values("priority_score", ascending=False).head(10)


# ─────────────────────────────────────────────
# 2. 4パネルレポート図の作成
# ─────────────────────────────────────────────

def build_story_report(df: pd.DataFrame, save_path: str = "report.png") -> None:
    """
    起承転結構造の4パネルレポート図を作成して保存する。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ
    save_path : str
        保存先ファイルパス（デフォルト: "report.png"）

    Panel構成
    ----------
    [1] 起: 課題    — 場所によって幸福感に大きな差がある（箱ひげ図）
    [2] 承: 発見    — 緑化率と幸福感の正の相関（散布図＋回帰直線）
    [3] 転: 深掘り  — 季節変動パターン（時系列）
    [4] 結: 提言    — 優先改善地点のランキング（横棒グラフ）
    """

    # --- データ集計 ---
    place_agg = aggregate_by_place(df)
    scatter_df = aggregate_green_happiness(df)
    weekly_df = aggregate_weekly(df)
    ranking_df = compute_priority_ranking(df)

    # --- カラーパレット ---
    place_types_order = ["公園", "住宅地", "商業施設", "駅前", "オフィス街"]
    cb_palette = {
        "公園": "#029E73",
        "住宅地": "#56B4E9",
        "商業施設": "#E69F00",
        "駅前": "#D55E00",
        "オフィス街": "#CC79A7",
    }

    # --- レイアウト設定 ---
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#fafafa")

    gs = GridSpec(
        nrows=2, ncols=2,
        figure=fig,
        hspace=0.42, wspace=0.35,
        left=0.07, right=0.97, top=0.88, bottom=0.06,
    )

    ax1 = fig.add_subplot(gs[0, 0])   # 起
    ax2 = fig.add_subplot(gs[0, 1])   # 承
    ax3 = fig.add_subplot(gs[1, 0])   # 転
    ax4 = fig.add_subplot(gs[1, 1])   # 結

    # ── 全体タイトル ──
    fig.text(
        0.5, 0.96,
        "都市空間の幸福感分析レポート: 緑化推進による市民生活向上の可能性",
        ha="center", va="top", fontsize=17, fontweight="bold", color="#1a1a2e",
    )
    fig.text(
        0.5, 0.92,
        "データ期間: 2024年4月〜9月  |  対象地点: 50地点  |  週次集計  |  乱数で生成した合成データ",
        ha="center", va="top", fontsize=11, color="#555",
    )

    # ───────────────────────────────────────────────
    # パネル1「起: 課題」— 場所種別ごとの幸福感分布（箱ひげ図）
    # ───────────────────────────────────────────────
    _add_panel_label(ax1, "起", "#c62828")
    data_by_type = [
        df[df["place_type"] == pt]["happiness_score"].values
        for pt in place_types_order
    ]
    bp = ax1.boxplot(
        data_by_type,
        tick_labels=place_types_order,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker=".", markersize=3, alpha=0.4),
    )
    for patch, pt in zip(bp["boxes"], place_types_order):
        patch.set_facecolor(cb_palette[pt])
        patch.set_alpha(0.75)

    ax1.set_title("① 課題: 場所によって幸福感は大きく異なる", fontsize=13, fontweight="bold", pad=8)
    ax1.set_xlabel("場所種別", fontsize=11)
    ax1.set_ylabel("幸福感スコア（0〜10）", fontsize=11)
    ax1.tick_params(axis="x", labelsize=10)
    ax1.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax1.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax1.spines[spine].set_visible(False)

    # 最大差に注釈
    max_med = place_agg["median"].max()
    min_med = place_agg["median"].min()
    diff = max_med - min_med
    ax1.annotate(
        f"最大差: {diff:.1f}点",
        xy=(1, max_med), xytext=(2.2, max_med + 0.4),
        fontsize=10, fontweight="bold", color="#c62828",
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#c62828", alpha=0.9),
    )

    # ───────────────────────────────────────────────
    # パネル2「承: 発見」— 緑化率 vs 幸福感（散布図＋回帰直線）
    # ───────────────────────────────────────────────
    _add_panel_label(ax2, "承", "#1565c0")
    markers = {"公園": "o", "住宅地": "s", "商業施設": "^", "駅前": "D", "オフィス街": "P"}
    for pt in place_types_order:
        sub = scatter_df[scatter_df["place_type"] == pt]
        ax2.scatter(
            sub["green_ratio"], sub["happiness_score"],
            color=cb_palette[pt], marker=markers[pt],
            s=60, alpha=0.8, edgecolors="white", linewidths=0.5,
            label=pt, zorder=3,
        )

    # 回帰直線
    x_all = scatter_df["green_ratio"].values
    y_all = scatter_df["happiness_score"].values
    slope, intercept, r_value, p_value, _ = stats.linregress(x_all, y_all)
    x_line = np.linspace(x_all.min(), x_all.max(), 100)
    ax2.plot(x_line, slope * x_line + intercept,
             color="#333", linewidth=2, linestyle="--", zorder=4, label=f"回帰直線 (r={r_value:.2f})")

    ax2.set_title("② 発見: 緑化率が高い地点ほど幸福感が高い", fontsize=13, fontweight="bold", pad=8)
    ax2.set_xlabel("緑化率（地点平均）", fontsize=11)
    ax2.set_ylabel("幸福感スコア（地点平均）", fontsize=11)
    ax2.legend(fontsize=9, ncol=2, loc="lower right", framealpha=0.9)
    ax2.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax2.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax2.spines[spine].set_visible(False)

    # 相関の有意性を注釈
    p_label = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    ax2.text(
        0.04, 0.96,
        f"r = {r_value:.2f},  {p_label}\n緑化率が1高い地点は\n幸福感が平均 +{slope:.1f}点（相関）",
        transform=ax2.transAxes, fontsize=10, va="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#e3f2fd", edgecolor="#1565c0", alpha=0.9),
    )

    # ───────────────────────────────────────────────
    # パネル3「転: 深掘り」— 場所種別ごとの季節変動（時系列）
    # ───────────────────────────────────────────────
    _add_panel_label(ax3, "転", "#4527a0")
    for pt in place_types_order:
        sub = weekly_df[weekly_df["place_type"] == pt].sort_values("week")
        ax3.plot(sub["week"], sub["happiness_score"],
                 color=cb_palette[pt], linewidth=2, label=pt, marker=".", markersize=4)

    # 夏季ハイライト
    ax3.axvspan(pd.Timestamp("2024-07-01"), pd.Timestamp("2024-08-31"),
                alpha=0.1, color="#ff8f00")
    ax3.text(pd.Timestamp("2024-07-25"), ax3.get_ylim()[1] if ax3.get_ylim()[1] > 0 else 9.0,
             "夏季", ha="center", va="top", fontsize=9, color="#e65100",
             bbox=dict(boxstyle="round", facecolor="#fff8e1", alpha=0.7))

    ax3.set_title("③ 深掘り: 公園は全期間で最も高く、季節差は小さい", fontsize=13, fontweight="bold", pad=8)
    ax3.set_xlabel("週", fontsize=11)
    ax3.set_ylabel("平均幸福感スコア（0〜10）", fontsize=11)
    ax3.tick_params(axis="x", rotation=25, labelsize=9)
    ax3.legend(fontsize=9, loc="lower left", ncol=2, framealpha=0.9)
    ax3.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax3.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax3.spines[spine].set_visible(False)

    # ───────────────────────────────────────────────
    # パネル4「結: 提言」— 優先改善地点ランキング（横棒グラフ）
    # ───────────────────────────────────────────────
    _add_panel_label(ax4, "結", "#2e7d32")
    ranking_df_sorted = ranking_df.sort_values("priority_score", ascending=True)
    bar_labels = [
        f"地点 {row['location_id']}（{row['place_type']}）"
        for _, row in ranking_df_sorted.iterrows()
    ]
    bar_colors_list = [cb_palette[pt] for pt in ranking_df_sorted["place_type"]]
    bars = ax4.barh(
        range(len(ranking_df_sorted)),
        ranking_df_sorted["priority_score"],
        color=bar_colors_list,
        edgecolor="white",
        height=0.7,
    )
    ax4.set_yticks(range(len(ranking_df_sorted)))
    ax4.set_yticklabels(bar_labels, fontsize=9)
    ax4.set_title("④ 提言: 優先的に改善すべき地点トップ10", fontsize=13, fontweight="bold", pad=8)
    ax4.set_xlabel("改善優先度スコア（幸福感の低さ × 来訪者数）", fontsize=10)
    ax4.xaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax4.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax4.spines[spine].set_visible(False)

    # 最上位に注釈
    top_bar = bars[-1]
    ax4.annotate(
        "最優先\n改善対象",
        xy=(top_bar.get_width(), top_bar.get_y() + top_bar.get_height() / 2),
        xytext=(10, 0), textcoords="offset points",
        fontsize=9, fontweight="bold", color="#c62828",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#c62828", alpha=0.9),
    )

    # 凡例（場所種別）
    legend_patches = [mpatches.Patch(color=cb_palette[pt], label=pt) for pt in place_types_order]
    ax4.legend(handles=legend_patches, fontsize=8, loc="lower right", ncol=2, framealpha=0.9)

    # --- 保存 ---
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存完了: {save_path}")


def _add_panel_label(ax: plt.Axes, label: str, color: str) -> None:
    """
    パネルの左上に起承転結ラベルを追加するヘルパー関数。

    Parameters
    ----------
    ax : plt.Axes
        対象の Axes
    label : str
        ラベルテキスト（「起」「承」「転」「結」）
    color : str
        ラベルの色（16進数カラーコード）
    """
    ax.text(
        -0.08, 1.08, label,
        transform=ax.transAxes,
        fontsize=18, fontweight="bold", color="white",
        ha="center", va="center",
        bbox=dict(boxstyle="circle,pad=0.3", facecolor=color, edgecolor="none"),
    )


# ─────────────────────────────────────────────
# 3. 演習問題
# ─────────────────────────────────────────────

EXERCISES = """
╔══════════════════════════════════════════════════════════════════════════════╗
║          第14回 演習問題: データストーリーテリング                          ║
╚══════════════════════════════════════════════════════════════════════════════╝

【演習1】ストーリー構造の理解
─────────────────────────────────
report.png の4パネルを参照して、以下の問いに答えてください。

(a) 各パネルは起承転結のどの役割を担っていますか？
    パネル1（箱ひげ図）: _______________
    パネル2（散布図）:   _______________
    パネル3（時系列）:   _______________
    パネル4（横棒）:     _______________

(b) パネル2で示された「緑化率と幸福感の相関」は因果関係と言えますか？
    その理由を含めて50字以内で答えてください。

【演習2】GridSpec の活用
─────────────────────────────────
以下のコードは2行3列のレイアウトを作成します。空欄を埋めてください。

    fig = plt.figure(figsize=(18, 10))
    gs = GridSpec(nrows=___, ncols=___, hspace=0.4, wspace=0.3)

    ax_top_left  = fig.add_subplot(gs[___, ___])   # 左上
    ax_top_right = fig.add_subplot(gs[___, ___])   # 右上（2列分を占有）
    ax_bottom    = fig.add_subplot(gs[___, :])     # 下段全体

【演習3】回帰直線の追加
─────────────────────────────────
散布図に回帰直線と相関係数を追加するコードを完成させてください。

    from scipy import stats
    import numpy as np

    x = df["green_ratio"].values
    y = df["happiness_score"].values

    slope, intercept, r_value, p_value, _ = stats.linregress(___, ___)

    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, ___________ * x_line + ___________, linestyle="--", color="black")

    ax.text(0.05, 0.95, f"r = {r_value:.2f}", transform=ax.transAxes)

【演習4】注釈（annotate）でストーリーを語る
─────────────────────────────────
パネル3（時系列）に「公園の7月が最高値」を示す注釈を追加するコードを書いてください。
ax.annotate() の xy（矢印先端）と xytext（テキスト位置）を適切に設定してください。

    # 公園の週次データ
    park_df = weekly_df[weekly_df["place_type"] == "公園"].sort_values("week")
    max_row = park_df.loc[park_df["happiness_score"].idxmax()]

    ax.annotate(
        "公園の\n最高値",
        xy=(max_row["week"], max_row["happiness_score"]),
        xytext=(________________),   # (Timestamp, スコア値) を入れる
        textcoords="data",
        arrowprops=dict(arrowstyle="->", color="green"),
        fontsize=10,
        color="green",
    )

【演習5】自分のデータでストーリーを作る
─────────────────────────────────
以下の要件で、独自の4パネルレポート図を作成してください。

  要件:
    1. テーマ: 「ストレスが高い地点と低い地点を比較し、改善提案をする」
    2. パネル1（起）: 場所種別ごとのストレス分布を示す（箱ひげ図または violin plot）
    3. パネル2（承）: 騒音レベルとストレスの関係を散布図で示す
    4. パネル3（転）: 最もストレスが高い場所種別の時系列変化を示す
    5. パネル4（結）: 「ストレス改善で幸福感が最も向上しそうな地点」トップ5を示す

  提出形式:
    - Pythonスクリプト（stress_report.py）
    - 生成された画像ファイル（stress_report.png）
    - 図タイトル・軸ラベル・注釈をすべて日本語で記述すること
    - colorblind 対応パレットを使用すること

"""


def print_exercises() -> None:
    """演習問題をコンソールに表示する。"""
    print(EXERCISES)


# ─────────────────────────────────────────────
# ヒント辞書（layer1_helper 用）
# ─────────────────────────────────────────────

HINTS = {
    1: [
        # L1: 方向性のみ
        "report.png の4パネルをよく見て、それぞれが「起承転結」のどの役割を担っているかを\n"
        "言語化してみましょう。また、パネル2の相関は因果を示すか、それとも相関だけかを\n"
        "データの取り方（観察研究）の観点から考えてください。",
        # L2: 使うべきAPIや手順
        "起承転結の対応:\n"
        "  起（問題提起）: 箱ひげ図で「場所による差」を示している\n"
        "  承（根拠・発見）: 散布図＋回帰直線で「緑化率との正の相関」を示している\n"
        "  転（深掘り）: 時系列で「季節変動」を示している\n"
        "  結（提言・行動）: 横棒で「優先改善地点」を示している\n"
        "相関と因果の違い: 交絡因子（公園に行く人は元々ポジティブ志向かも）を考慮してください。",
        # L3: コード断片
        "# ストーリー構造の確認コード例\n"
        "for ax_label, role in zip(['ax1','ax2','ax3','ax4'], ['起','承','転','結']):\n"
        "    print(f'{ax_label}: {role}')\n"
        "\n"
        "# パネル2の相関確認\n"
        "from scipy import stats\n"
        "slope, intercept, r, p, _ = stats.linregress(\n"
        "    scatter_df['green_ratio'], scatter_df['happiness_score'])\n"
        "print(f'r={r:.2f}, p={p:.4f}')  # 相関係数と有意確率\n"
        "# r が高くても観察研究では因果とは言い切れない点を答えてください。",
    ],
    2: [
        # L1: 方向性のみ
        "GridSpec を使うと、サブプロットのサイズや配置を柔軟に指定できます。\n"
        "nrows / ncols でグリッド全体の行列数を決め、スライス（:）で複数セルをまたぐことができます。",
        # L2: 使うべきAPIや手順
        "GridSpec の基本:\n"
        "  gs = GridSpec(nrows=2, ncols=3, hspace=0.4, wspace=0.3)\n"
        "  ax = fig.add_subplot(gs[行インデックス, 列インデックス])\n"
        "\n"
        "複数セルをまたぐには:\n"
        "  gs[0, 1:]   # 0行目の1列目以降すべて\n"
        "  gs[1, :]    # 1行目の全列\n"
        "  gs[:, 0]    # 全行の0列目\n"
        "\n"
        "演習の空欄:\n"
        "  gs = GridSpec(nrows=2, ncols=3, ...)\n"
        "  ax_top_left  = fig.add_subplot(gs[0, 0])\n"
        "  ax_top_right = fig.add_subplot(gs[0, 1:])   # 右側2列分\n"
        "  ax_bottom    = fig.add_subplot(gs[1, :])",
        # L3: コード断片
        "fig = plt.figure(figsize=(18, 10))\n"
        "gs = GridSpec(nrows=2, ncols=3, hspace=0.4, wspace=0.3)\n"
        "\n"
        "ax_top_left  = fig.add_subplot(gs[0, 0])   # 左上（1列分）\n"
        "ax_top_right = fig.add_subplot(gs[0, 1:])  # 右上（2列分を占有）\n"
        "ax_bottom    = fig.add_subplot(gs[1, :])   # 下段全体（3列分）\n"
        "\n"
        "# 確認\n"
        "print(ax_top_left, ax_top_right, ax_bottom)",
    ],
    3: [
        # L1: 方向性のみ
        "scipy.stats.linregress() を使って回帰係数（slope）と切片（intercept）を求め、\n"
        "それを使って直線を描きます。空欄には x と y のデータ配列、slope と intercept が入ります。",
        # L2: 使うべきAPIや手順
        "回帰直線を描く手順:\n"
        "  1. stats.linregress(x, y) で slope, intercept, r_value, p_value を取得\n"
        "  2. x の最小値から最大値まで np.linspace() で等間隔点を生成\n"
        "  3. ax.plot(x_line, slope * x_line + intercept) で直線を描く\n"
        "  4. ax.text() で r 値を表示する\n"
        "\n"
        "空欄の答え:\n"
        "  stats.linregress(x, y)  →  第1引数が x、第2引数が y\n"
        "  ax.plot(x_line, slope * x_line + intercept, ...)",
        # L3: コード断片
        "from scipy import stats\n"
        "import numpy as np\n"
        "\n"
        "x = df['green_ratio'].values\n"
        "y = df['happiness_score'].values\n"
        "\n"
        "slope, intercept, r_value, p_value, _ = stats.linregress(x, y)\n"
        "\n"
        "x_line = np.linspace(x.min(), x.max(), 100)\n"
        "ax.plot(x_line, slope * x_line + intercept,\n"
        "        linestyle='--', color='black', label=f'回帰直線 (r={r_value:.2f})')\n"
        "\n"
        "ax.text(0.05, 0.95, f'r = {r_value:.2f}',\n"
        "        transform=ax.transAxes, fontsize=11, va='top')",
    ],
    4: [
        # L1: 方向性のみ
        "ax.annotate() の xy に「矢印の先端となるデータ座標」を、\n"
        "xytext に「テキストを表示する位置」を指定します。\n"
        "パネル3の時系列グラフで公園の最高値を見つけて、その座標を調べてみましょう。",
        # L2: 使うべきAPIや手順
        "annotate() で時系列グラフに注釈を付ける手順:\n"
        "  1. park_df.loc[park_df['happiness_score'].idxmax()] で最高値の行を取得\n"
        "  2. xy=(max_row['week'], max_row['happiness_score']) を矢印先端に設定\n"
        "  3. xytext には textcoords='data' のときは同じデータ座標系の別の点を指定\n"
        "     例: xytext=(pd.Timestamp('2024-06-01'), max_row['happiness_score'] + 0.5)\n"
        "  4. arrowprops=dict(arrowstyle='->', color='green') で矢印スタイルを指定",
        # L3: コード断片
        "park_df = weekly_df[weekly_df['place_type'] == '公園'].sort_values('week')\n"
        "max_row = park_df.loc[park_df['happiness_score'].idxmax()]\n"
        "\n"
        "ax.annotate(\n"
        "    '公園の\\n最高値',\n"
        "    xy=(max_row['week'], max_row['happiness_score']),\n"
        "    xytext=(pd.Timestamp('2024-06-10'), max_row['happiness_score'] + 0.8),\n"
        "    textcoords='data',\n"
        "    arrowprops=dict(arrowstyle='->', color='green', lw=1.5),\n"
        "    fontsize=10,\n"
        "    color='green',\n"
        "    bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f5e9', alpha=0.9),\n"
        ")",
    ],
    5: [
        # L1: 方向性のみ
        "stress_report.py を新たに作成し、stress_score と noise_level を中心に4パネルを構成します。\n"
        "build_story_report() の実装を参考に、GridSpec のレイアウトから始めてみましょう。",
        # L2: 使うべきAPIや手順
        "作成手順:\n"
        "  1. GridSpec(nrows=2, ncols=2) で4分割レイアウトを作る\n"
        "  2. パネル1: df.boxplot(column='stress_score', by='place_type') または\n"
        "              ax.violinplot() を使う\n"
        "  3. パネル2: ax.scatter(noise_level, stress_score) で散布図を描く\n"
        "  4. パネル3: 最もストレスが高い place_type を特定してその時系列を描く\n"
        "  5. パネル4: 「ストレス改善で幸福感が最も向上しそうな地点」\n"
        "              = stress_score が高く happiness_score が低い地点\n"
        "  6. fig.savefig('stress_report.png', dpi=150, bbox_inches='tight')\n"
        "  colorblind パレット: sns.color_palette('colorblind', n_colors=5)",
        # L3: コード断片
        "import matplotlib.pyplot as plt\n"
        "from matplotlib.gridspec import GridSpec\n"
        "import seaborn as sns\n"
        "\n"
        "fig = plt.figure(figsize=(18, 14))\n"
        "gs = GridSpec(nrows=2, ncols=2, hspace=0.42, wspace=0.35,\n"
        "              left=0.07, right=0.97, top=0.88, bottom=0.06)\n"
        "ax1 = fig.add_subplot(gs[0, 0])  # 起: ストレス分布\n"
        "ax2 = fig.add_subplot(gs[0, 1])  # 承: 騒音 vs ストレス\n"
        "ax3 = fig.add_subplot(gs[1, 0])  # 転: 時系列\n"
        "ax4 = fig.add_subplot(gs[1, 1])  # 結: 改善優先地点\n"
        "\n"
        "# パネル4の優先度計算例\n"
        "loc_agg = df.groupby('location_id').agg(\n"
        "    stress_mean=('stress_score', 'mean'),\n"
        "    happiness_mean=('happiness_score', 'mean'),\n"
        ").reset_index()\n"
        "loc_agg['priority'] = loc_agg['stress_mean'] - loc_agg['happiness_mean']\n"
        "top5 = loc_agg.nlargest(5, 'priority')\n"
        "\n"
        "fig.savefig('stress_report.png', dpi=150, bbox_inches='tight')",
    ],
}


# ─────────────────────────────────────────────
# 自動チェック関数（layer1_helper 用）
# ─────────────────────────────────────────────

def build_checks(df: pd.DataFrame) -> list:
    """
    出力ファイルの存在と基本的なデータ形状を検証するチェックリストを返す。

    Parameters
    ----------
    df : pd.DataFrame
        load_data() で読み込んだデータフレーム

    Returns
    -------
    list of (説明str, 合否bool, 失敗時アドバイスstr)
    """
    out_dir = Path(__file__).parent

    checks = [
        (
            "report.png が生成されている",
            (out_dir / "report.png").exists()
            and (out_dir / "report.png").stat().st_size > 0,
            "`python exercise.py` を実行して report.png を生成してください",
        ),
        (
            "データに必要な列が存在する（happiness_score, place_type, green_ratio, stress_score）",
            all(c in df.columns for c in
                ["happiness_score", "place_type", "green_ratio", "stress_score"]),
            "load_data() の戻り値に必要な列が含まれていません。shared_data.py を確認してください",
        ),
        (
            "データが100行以上ある",
            len(df) >= 100,
            f"データが少なすぎます（現在 {len(df)} 行）。shared_data.py を再実行してください",
        ),
        (
            "report.png のファイルサイズが 50 KB 以上ある（4パネルが正常に描画されている）",
            (out_dir / "report.png").exists()
            and (out_dir / "report.png").stat().st_size >= 50_000,
            "report.png が小さすぎます。GridSpec の4パネルがすべて描画されているか確認してください",
        ),
    ]
    return checks


# ─────────────────────────────────────────────
# メイン実行ブロック
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第14回 演習: データストーリーテリング")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        _sys.exit(0)

    try:
        print("データを読み込んでいます...")
        df = load_data()
        print(f"データ形状: {df.shape}")

        print("レポート図を生成しています...")
        build_story_report(df, save_path=str(Path(__file__).parent / "report.png"))

        print_exercises()

        print("\n=== 完了 ===")
        print("生成ファイル:")
        print("  - report.png  ... 起承転結4パネルレポート図")

        if args.check:
            run_checks(build_checks(df))
    except Exception as e:
        explain_error(e)
