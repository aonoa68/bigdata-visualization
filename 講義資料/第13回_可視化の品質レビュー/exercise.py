"""
第13回 演習: 可視化の品質レビュー
===================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香

テーマ: 相互レビューにより、作成した可視化の品質（可読性・認知負荷・アクセシビリティ）を改善する

実行方法:
    python exercise.py

出力:
    fig_quality_before_after.png  ... before/after 比較図（認知負荷・チャートジャンク）
    fig_accessibility.png         ... アクセシビリティ対応の実演
    fig_annotation.png            ... 注釈・強調の活用例
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from matplotlib.gridspec import GridSpec
import seaborn as sns
from pathlib import Path

# 日本語フォント設定（macOS / 環境によって変更してください）
matplotlib.rcParams["font.family"] = "Hiragino Sans"
matplotlib.rcParams["axes.unicode_minus"] = False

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

    rows = []
    pt_list = rng.choice(place_types, size=n_locations)
    weeks = pd.date_range("2024-04-01", periods=n_weeks, freq="W-MON")
    for loc_id, pt in enumerate(pt_list, 1):
        for t, week in enumerate(weeks):
            season = np.sin(2 * np.pi * t / 52)
            green = float(np.clip(base_green[pt] + 0.05 * season + rng.normal(0, 0.03), 0, 1))
            happiness = float(np.clip(base_happiness[pt] + 1.5 * green + rng.normal(0, 0.5), 0, 10))
            stress = float(np.clip(10 - happiness + rng.normal(0, 0.8), 0, 10))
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
# 1. データ-インク比の計算（Tufte's principle）
# ─────────────────────────────────────────────

def compute_data_ink_ratio(n_data_elements: int, n_ink_elements: int) -> float:
    """
    データ-インク比を計算する（Tufte, 1983 の概念を簡易的に数値化）。

    Parameters
    ----------
    n_data_elements : int
        データを直接表現しているインク要素の数（棒・点・線など）
    n_ink_elements : int
        グラフ全体のインク要素の総数（グリッド線・枠・凡例・飾りを含む）

    Returns
    -------
    float
        データ-インク比（1.0 に近いほど優れた可視化）
    """
    if n_ink_elements == 0:
        return 0.0
    return n_data_elements / n_ink_elements


def print_data_ink_examples() -> None:
    """典型的なグラフのデータ-インク比の例を表示する。"""
    examples = [
        ("3Dグラフ（装飾あり）",     5,  40),
        ("棒グラフ（グリッド・枠あり）", 5,  20),
        ("棒グラフ（グリッドなし・枠なし）", 5, 7),
        ("最小化された棒グラフ",      5,   6),
    ]
    print("=" * 55)
    print("データ-インク比の例（Tufte, 1983）")
    print("=" * 55)
    for label, data_el, total_el in examples:
        ratio = compute_data_ink_ratio(data_el, total_el)
        bar = "█" * int(ratio * 20)
        print(f"{label:<28} {ratio:.2f}  {bar}")
    print()


# ─────────────────────────────────────────────
# 2. Before/After 比較図（チャートジャンク）
# ─────────────────────────────────────────────

def plot_before_after_chart_junk(df: pd.DataFrame, save_path: str = "fig_quality_before_after.png") -> None:
    """
    チャートジャンク除去の before/after を並べて示す。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ
    save_path : str
        保存先ファイルパス
    """
    # 場所種別ごとの平均幸福感スコアを集計
    summary = df.groupby("place_type")["happiness_score"].mean().sort_values()
    categories = summary.index.tolist()
    values = summary.values

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("チャートジャンク除去: Before / After", fontsize=16, fontweight="bold", y=1.02)

    # --- Before: チャートジャンクが多い例 ---
    ax_b = axes[0]
    ax_b.set_facecolor("#e0e0ff")           # 不要な背景色
    bars_b = ax_b.bar(categories, values,
                      color=["#ff0000", "#00ff00", "#0000ff", "#ffff00", "#ff00ff"],
                      edgecolor="black", linewidth=2, width=0.9)
    ax_b.set_title("Before（改善前）", fontsize=14, color="red", style="italic")
    ax_b.set_xlabel("場所種別", fontsize=10)
    ax_b.set_ylabel("平均幸福感スコア", fontsize=10)
    ax_b.set_ylim(0, 12)
    ax_b.grid(True, axis="both", linestyle="--", linewidth=0.8, alpha=0.9)  # 縦横両方のグリッド
    ax_b.tick_params(axis="x", rotation=45)
    # 不要な枠線を全て表示（デフォルトのまま）
    for spine in ax_b.spines.values():
        spine.set_linewidth(2)
    # 不要な数値ラベル（全データに表示）
    for bar, val in zip(bars_b, values):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                  f"{val:.4f}", ha="center", va="bottom", fontsize=7)
    # 問題点の注記
    ax_b.text(0.02, 0.97, "問題点:\n- 不要な背景色\n- 縦横グリッド過多\n- 過剰な色数\n- 不要な小数桁",
              transform=ax_b.transAxes, fontsize=9, va="top",
              bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    # --- After: チャートジャンクを除去した例 ---
    ax_a = axes[1]
    # colorblind 対応パレットから1色を使い、ハイライトのみ差別化
    base_color = "#0173B2"   # seaborn colorblind の1色目
    highlight_color = "#DE8F05"   # seaborn colorblind の2色目
    bar_colors = [highlight_color if c == "公園" else base_color for c in categories]

    bars_a = ax_a.bar(categories, values, color=bar_colors, edgecolor="none", width=0.65)
    ax_a.set_title("After（改善後）", fontsize=14, color="#2e7d32", fontweight="bold")
    ax_a.set_xlabel("場所種別", fontsize=12)
    ax_a.set_ylabel("平均幸福感スコア（0〜10）", fontsize=12)
    ax_a.set_ylim(0, 9)

    # 横グリッドのみ、薄く
    ax_a.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.5, color="gray")
    ax_a.set_axisbelow(True)

    # 不要な枠線を除去
    for spine in ["top", "right"]:
        ax_a.spines[spine].set_visible(False)
    ax_a.spines["left"].set_linewidth(0.5)
    ax_a.spines["bottom"].set_linewidth(0.5)

    # 最大値のみラベル表示
    max_idx = values.argmax()
    ax_a.text(max_idx, values[max_idx] + 0.1, f"{values[max_idx]:.1f}",
              ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax_a.tick_params(axis="x", rotation=30, labelsize=11)
    ax_a.tick_params(axis="y", labelsize=10)

    # 改善点の注記
    ax_a.text(0.02, 0.97, "改善点:\n- 背景を白に\n- 横グリッドのみ・薄く\n- 単色＋強調1色\n- 最大値のみ注記",
              transform=ax_a.transAxes, fontsize=9, va="top",
              bbox=dict(boxstyle="round", facecolor="#e8f5e9", alpha=0.9))

    # データ-インク比の表示
    ratio_before = compute_data_ink_ratio(5, 35)
    ratio_after = compute_data_ink_ratio(5, 9)
    fig.text(0.27, -0.04, f"データ-インク比: {ratio_before:.2f}", ha="center", fontsize=11, color="red")
    fig.text(0.73, -0.04, f"データ-インク比: {ratio_after:.2f}", ha="center", fontsize=11, color="#2e7d32")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存完了: {save_path}")


# ─────────────────────────────────────────────
# 3. アクセシビリティ対応の実演
# ─────────────────────────────────────────────

def plot_accessibility_demo(df: pd.DataFrame, save_path: str = "fig_accessibility.png") -> None:
    """
    色覚多様性対応・フォントサイズ・高コントラスト配色の before/after を示す。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ
    save_path : str
        保存先ファイルパス
    """
    # 散布図用データ: 緑化率 vs 幸福感（場所種別で色分け）
    scatter_df = df.groupby(["location_id", "place_type"]).agg(
        green_ratio=("green_ratio", "mean"),
        happiness_score=("happiness_score", "mean"),
    ).reset_index()

    place_types = scatter_df["place_type"].unique()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("アクセシビリティ対応: Before / After", fontsize=16, fontweight="bold")

    # --- Before: アクセシビリティ非対応 ---
    ax_b = axes[0]
    # 色覚多様性で区別しにくい赤・緑の組み合わせなど
    bad_colors = ["#ff0000", "#00cc00", "#0000ff", "#ff8800", "#cc00cc"]
    for i, pt in enumerate(place_types):
        sub = scatter_df[scatter_df["place_type"] == pt]
        ax_b.scatter(sub["green_ratio"], sub["happiness_score"],
                     color=bad_colors[i % len(bad_colors)], label=pt, s=30, alpha=0.7)
    ax_b.set_title("Before（改善前）", fontsize=10)  # フォント小さい
    ax_b.set_xlabel("緑化率", fontsize=8)
    ax_b.set_ylabel("幸福感スコア", fontsize=8)
    ax_b.legend(fontsize=7, loc="lower right")
    ax_b.text(0.02, 0.97, "問題点:\n- 赤と緑が混在\n- フォントサイズが小さい\n- 点のサイズが均一で区別困難",
              transform=ax_b.transAxes, fontsize=9, va="top",
              bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    # --- After: アクセシビリティ対応 ---
    ax_a = axes[1]
    # seaborn colorblind パレット（色覚多様性対応）
    cb_palette = sns.color_palette("colorblind", n_colors=len(place_types))
    # 形状も変えることで色に依存しない区別を実現
    markers = ["o", "s", "^", "D", "P"]
    for i, pt in enumerate(place_types):
        sub = scatter_df[scatter_df["place_type"] == pt]
        ax_a.scatter(sub["green_ratio"], sub["happiness_score"],
                     color=cb_palette[i], marker=markers[i], label=pt,
                     s=60, alpha=0.8, edgecolors="white", linewidths=0.5)

    ax_a.set_title("After（改善後）", fontsize=14, fontweight="bold")  # フォント大きく
    ax_a.set_xlabel("緑化率（0〜1）", fontsize=13)
    ax_a.set_ylabel("幸福感スコア（0〜10）", fontsize=13)
    ax_a.tick_params(labelsize=11)
    ax_a.legend(fontsize=11, loc="lower right", title="場所種別", title_fontsize=11,
                framealpha=0.9)

    # 枠線整理
    for spine in ["top", "right"]:
        ax_a.spines[spine].set_visible(False)

    ax_a.text(0.02, 0.97, "改善点:\n- colorblind パレット使用\n- 色＋形状で二重符号化\n- フォントサイズを拡大",
              transform=ax_a.transAxes, fontsize=9, va="top",
              bbox=dict(boxstyle="round", facecolor="#e8f5e9", alpha=0.9))

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存完了: {save_path}")


# ─────────────────────────────────────────────
# 4. 注釈（annotate）の活用例
# ─────────────────────────────────────────────

def plot_annotation_demo(df: pd.DataFrame, save_path: str = "fig_annotation.png") -> None:
    """
    グラフへの注釈・矢印・強調表示の実演。時系列グラフで重要な転換点を示す。

    Parameters
    ----------
    df : pd.DataFrame
        都市感情データ
    save_path : str
        保存先ファイルパス
    """
    # 全地点の週次平均幸福感スコア
    weekly_avg = df.groupby("week")["happiness_score"].mean().reset_index()
    weekly_avg = weekly_avg.sort_values("week")

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(weekly_avg["week"], weekly_avg["happiness_score"],
            color="#1565c0", linewidth=2.5, zorder=3)
    ax.fill_between(weekly_avg["week"], weekly_avg["happiness_score"],
                    alpha=0.15, color="#1565c0")

    # 最大値・最小値を自動検出して注釈
    max_row = weekly_avg.loc[weekly_avg["happiness_score"].idxmax()]
    min_row = weekly_avg.loc[weekly_avg["happiness_score"].idxmin()]

    ax.annotate(
        f"最高値\n{max_row['happiness_score']:.2f}点",
        xy=(max_row["week"], max_row["happiness_score"]),
        xytext=(20, 20), textcoords="offset points",
        fontsize=11, fontweight="bold", color="#c62828",
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.8),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#ffebee", edgecolor="#c62828", alpha=0.9),
    )
    ax.annotate(
        f"最低値\n{min_row['happiness_score']:.2f}点",
        xy=(min_row["week"], min_row["happiness_score"]),
        xytext=(20, -35), textcoords="offset points",
        fontsize=11, fontweight="bold", color="#1565c0",
        arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.8),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#e3f2fd", edgecolor="#1565c0", alpha=0.9),
    )

    # 夏（7-8月）の期間をハイライト
    summer_start = pd.Timestamp("2024-07-01")
    summer_end = pd.Timestamp("2024-08-31")
    ax.axvspan(summer_start, summer_end, alpha=0.12, color="#ff8f00", zorder=1)
    ax.text(pd.Timestamp("2024-07-25"), ax.get_ylim()[1] * 0.98, "夏季",
            ha="center", va="top", fontsize=11, color="#e65100",
            bbox=dict(boxstyle="round", facecolor="#fff8e1", alpha=0.7))

    ax.set_title("週次平均幸福感スコアの推移（2024年4〜9月）\n注釈と強調表示の活用例",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("週", fontsize=13)
    ax.set_ylabel("平均幸福感スコア（0〜10）", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"保存完了: {save_path}")


# ─────────────────────────────────────────────
# 5. 演習問題（レビューチェックリスト形式）
# ─────────────────────────────────────────────

EXERCISES = """
╔══════════════════════════════════════════════════════════════════════════════╗
║            第13回 演習問題: 可視化品質レビューチェックリスト               ║
╚══════════════════════════════════════════════════════════════════════════════╝

【演習1】チャートジャンクの特定
─────────────────────────────────
fig_quality_before_after.png の "Before" グラフを見て、以下のチェックリストに
○×で答えてください。

  □ 背景色は白（または薄いグレー）か?
  □ グリッド線は最小限（横軸のみ）か?
  □ 色数は4色以内か?
  □ データラベルは必要最小限か?
  □ 3D効果・影・グラデーションは使用していないか?

質問: 上記のどの項目が "Before" グラフで問題になっていましたか?
      "After" での修正方法と、データ-インク比の変化（Before: {:.2f} → After: {:.2f}）
      を説明してください。

【演習2】色覚多様性対応
─────────────────────────────────
fig_accessibility.png を参照してください。

(a) seaborn の colorblind パレットを使って、5種類の場所を色分けするコードを
    完成させてください:

    import seaborn as sns
    palette = sns.color_palette("__________", n_colors=5)
    # ヒント: "colorblind" がアクセシビリティ対応パレット名

(b) 色だけでなく「形状」も変えることをなぜ推奨するのか、30字以内で説明してください。

(c) 日本における P 型（第1型）色覚多様性の割合は男性で約何%でしょうか?
    (lecture.md を参照してください)

【演習3】フォントサイズの基準
─────────────────────────────────
以下のグラフ要素について、推奨フォントサイズの大小順（大→小）に並べ替えてください:

  A. 凡例テキスト      B. グラフタイトル     C. 軸ラベル
  D. 目盛りラベル      E. データラベル（注釈）

正しい順序: _____ → _____ → _____ → _____ → _____

【演習4】annotate の実装
─────────────────────────────────
fig_annotation.png を参考に、scatter plot の最大値点に矢印注釈を追加するコードを
書いてください。下記の空欄を埋めてください:

    max_idx = df["happiness_score"].idxmax()
    max_row = df.loc[max_idx]

    ax.annotate(
        f"最高値 {{max_row['happiness_score']:.1f}}",
        xy=(__________, __________),        # 矢印の先端（データ座標）
        xytext=(__________, __________),    # テキストのオフセット（ポイント単位）
        textcoords="__________",            # "offset points" を入れる
        arrowprops=dict(arrowstyle="__________"),  # "->" を入れる
    )

【演習5】LMS非同期ピアレビュー（授業後7日以内に提出）
─────────────────────────────────
LMSで割り当てられた担当者2名のグラフ（PNG）をダウンロードして、
1名につき1枚、以下の形式で評価文章を書き、LMSのコメント欄に貼り付けて提出してください。

口頭説明は不要です。読んで伝わる文章で書けばOKです。

  ────────────── ここからコピーして記入 ──────────────

  【ピアレビューシート】
  担当者のファイル名: ___________________________

  ① 可読性（/5点）: _____
     コメント（何が良かった／何を直すといいか、具体的に）:


  ② データ-インク比（/5点）: _____
     コメント:


  ③ 色のアクセシビリティ（/5点）: _____
     コメント:


  ④ 注釈・強調（/5点）: _____
     コメント:


  ⑤ 総合デザイン（/5点）: _____
     コメント:


  合計: _____ / 25点

  最も改善効果が高いと思う1点（コードスニペット付きで）:


  ────────────── ここまで ──────────────

ヒント: lecture.md のチェックリスト20項目と「良いコメントの例」を
        参照しながら書くと書きやすいです。

""".format(compute_data_ink_ratio(5, 35), compute_data_ink_ratio(5, 9))


def print_exercises() -> None:
    """演習問題をコンソールに表示する。"""
    print(EXERCISES)


# ─────────────────────────────────────────────
# ヒント辞書（layer1_helper 用）
# ─────────────────────────────────────────────

HINTS = {
    1: [
        # L1: 方向性のみ
        "Beforeグラフを見て、Tufteの「データ-インク比」の観点から不要な要素を探してください。\n"
        "視覚的ノイズになっているものを5つ以上見つけることを目標にしましょう。",
        # L2: 使うべきAPIや手順
        "チェックリストの各項目を一つずつ確認します。\n"
        "- 背景色: ax.set_facecolor() で設定されている色を確認\n"
        "- グリッド: ax.grid(axis=...) の引数で縦横どちらかに絞れる\n"
        "- 色数: bar() に渡している color リストの要素数を数える\n"
        "- データラベル: ax.text() が全棒に付いているか最大値のみか\n"
        "compute_data_ink_ratio() の戻り値を Before / After で比較してください。",
        # L3: コード断片
        "# Before の問題点を確認するコード例\n"
        "ratio_before = compute_data_ink_ratio(5, 35)   # => 0.14\n"
        "ratio_after  = compute_data_ink_ratio(5, 9)    # => 0.56\n"
        "print(f'Before: {ratio_before:.2f}, After: {ratio_after:.2f}')\n"
        "# Before では縦横両方のグリッドが axis='both' で引かれている点がポイント。",
    ],
    2: [
        # L1: 方向性のみ
        "fig_accessibility.png の After グラフでは「色だけに頼らない」工夫が施されています。\n"
        "色覚多様性とは何か、そしてなぜ形状を併用するのかを考えてみましょう。",
        # L2: 使うべきAPIや手順
        "seaborn の colorblind パレットを使うには:\n"
        "  import seaborn as sns\n"
        "  palette = sns.color_palette('colorblind', n_colors=5)\n"
        "形状（marker）を変えることで、色だけでなく形でも種別を区別できます。\n"
        "ax.scatter(..., marker=markers[i]) のように marker 引数を指定します。\n"
        "日本の男性における P 型色覚多様性の割合は lecture.md を参照してください。",
        # L3: コード断片
        "import seaborn as sns\n"
        "palette = sns.color_palette('colorblind', n_colors=5)\n"
        "markers = ['o', 's', '^', 'D', 'P']\n"
        "for i, pt in enumerate(place_types):\n"
        "    sub = df[df['place_type'] == pt]\n"
        "    ax.scatter(sub['green_ratio'], sub['happiness_score'],\n"
        "               color=palette[i], marker=markers[i], label=pt)\n"
        "# 色 + 形状の二重符号化（dual encoding）により\n"
        "# 色覚多様性の方でも判別できるようになります。",
    ],
    3: [
        # L1: 方向性のみ
        "グラフ要素のフォントサイズは「情報の重要度」に対応させると読みやすくなります。\n"
        "タイトル・軸ラベル・凡例・目盛り・データラベルを重要度順に並べ直してください。",
        # L2: 使うべきAPIや手順
        "matplotlib でフォントサイズを設定する主な方法:\n"
        "  ax.set_title('タイトル', fontsize=14)       # タイトル（最大）\n"
        "  ax.set_xlabel('ラベル', fontsize=12)         # 軸ラベル\n"
        "  ax.tick_params(labelsize=10)                 # 目盛り\n"
        "  ax.legend(fontsize=10)                       # 凡例\n"
        "  ax.text(..., fontsize=9)                     # データラベル（最小）\n"
        "この教材での目安（唯一の正解とは限りません）: タイトル > 軸ラベル ≒ 凡例 > 目盛り > データラベル",
        # L3: コード断片
        "# 推奨フォントサイズの例（大→小）\n"
        "# B（タイトル）  fontsize=14\n"
        "# C（軸ラベル）  fontsize=12\n"
        "# A（凡例）      fontsize=10〜11\n"
        "# D（目盛り）    fontsize=10\n"
        "# E（データラベル）fontsize=9\n"
        "# 正しい順序: B → C → A → D → E",
    ],
    4: [
        # L1: 方向性のみ
        "ax.annotate() は「矢印の先端（xy）」と「テキストの位置（xytext）」の2点を指定します。\n"
        "fig_annotation.png のコードを参考に、空欄に何が入るかを推測してください。",
        # L2: 使うべきAPIや手順
        "ax.annotate() の主要引数:\n"
        "  xy=(x_data, y_data)        # 矢印が指すデータ座標\n"
        "  xytext=(dx, dy)            # テキスト位置（offset points の場合はポイント単位のオフセット）\n"
        "  textcoords='offset points' # xytext をオフセット（ポイント単位）として解釈\n"
        "  arrowprops=dict(arrowstyle='->')\n"
        "散布図で使うなら xy=(max_row['green_ratio'], max_row['happiness_score']) のように\n"
        "データの x, y 列を指定します。",
        # L3: コード断片
        "max_idx = df['happiness_score'].idxmax()\n"
        "max_row = df.loc[max_idx]\n"
        "\n"
        "ax.annotate(\n"
        "    f\"最高値 {max_row['happiness_score']:.1f}\",\n"
        "    xy=(max_row['green_ratio'], max_row['happiness_score']),\n"
        "    xytext=(20, 10),\n"
        "    textcoords='offset points',\n"
        "    arrowprops=dict(arrowstyle='->'),\n"
        ")",
    ],
    5: [
        # L1: 方向性のみ
        "LMSのピアレビューフォームは5項目それぞれに「点数」と「具体的なコメント」が必要です。\n"
        "「なぜその点数か」を説明できる根拠を図から探しながらコメントを書きましょう。",
        # L2: 使うべきAPIや手順
        "フォーム記入のポイント:\n"
        "① ファイル名を正確にコピーして記入する\n"
        "② 各項目の点数は /5 点満点で整数または 0.5 刻みで記入\n"
        "③ コメントは「何が良かった」または「どこを直すといいか」を具体的に\n"
        "④ 最後の「最も改善効果が高い1点」にはコードスニペットを添付する\n"
        "lecture.md の「良いコメントの例」を参照すると書きやすくなります。",
        # L3: コード断片
        "# フォーム記入例（コメント欄に貼り付ける）\n"
        "# ─────────────────────────────────\n"
        "# 【ピアレビューシート】\n"
        "# 担当者のファイル名: example_vis.png\n"
        "#\n"
        "# ① 可読性（/5点）: 4\n"
        "#    コメント: 軸ラベルが明確で読みやすい。\n"
        "#             タイトルをより主張的にするとさらに良くなる。\n"
        "#\n"
        "# ② データ-インク比（/5点）: 3\n"
        "#    コメント: 縦横グリッドが多すぎる。横のみに絞ると改善される。\n"
        "#    改善コード例:\n"
        "#      ax.grid(True, axis='y', linestyle='--', alpha=0.4)\n"
        "# ─────────────────────────────────",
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
            "fig_quality_before_after.png が生成されている",
            (out_dir / "fig_quality_before_after.png").exists()
            and (out_dir / "fig_quality_before_after.png").stat().st_size > 0,
            "`python exercise.py` を実行して fig_quality_before_after.png を生成してください",
        ),
        (
            "fig_accessibility.png が生成されている",
            (out_dir / "fig_accessibility.png").exists()
            and (out_dir / "fig_accessibility.png").stat().st_size > 0,
            "`python exercise.py` を実行して fig_accessibility.png を生成してください",
        ),
        (
            "fig_annotation.png が生成されている",
            (out_dir / "fig_annotation.png").exists()
            and (out_dir / "fig_annotation.png").stat().st_size > 0,
            "`python exercise.py` を実行して fig_annotation.png を生成してください",
        ),
        (
            "データに必要な列が存在する（happiness_score, place_type, green_ratio）",
            all(c in df.columns for c in ["happiness_score", "place_type", "green_ratio"]),
            "load_data() の戻り値に必要な列が含まれていません。shared_data.py を確認してください",
        ),
        (
            "データが100行以上ある",
            len(df) >= 100,
            f"データが少なすぎます（現在 {len(df)} 行）。shared_data.py を再実行してください",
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

    parser = make_parser("第13回 演習: 可視化の品質レビュー")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        _sys.exit(0)

    try:
        print("データを読み込んでいます...")
        df = load_data()
        print(f"データ形状: {df.shape}")

        # データ-インク比の例を表示
        print_data_ink_examples()

        # グラフ生成
        print("グラフを生成しています...")
        plot_before_after_chart_junk(df, save_path=str(Path(__file__).parent / "fig_quality_before_after.png"))
        plot_accessibility_demo(df, save_path=str(Path(__file__).parent / "fig_accessibility.png"))
        plot_annotation_demo(df, save_path=str(Path(__file__).parent / "fig_annotation.png"))

        # 演習問題を表示
        print_exercises()

        print("\n=== 完了 ===")
        print("生成ファイル:")
        print("  - fig_quality_before_after.png  ... チャートジャンク before/after")
        print("  - fig_accessibility.png         ... アクセシビリティ対応 before/after")
        print("  - fig_annotation.png            ... 注釈・強調の活用例")

        if args.check:
            run_checks(build_checks(df))
    except Exception as e:
        explain_error(e)
