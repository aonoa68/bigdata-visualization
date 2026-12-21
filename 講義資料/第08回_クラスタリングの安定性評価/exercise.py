"""
第08回 演習: クラスタリングの安定性評価（シルエット分析 + ブートストラップ）
ビッグデータ応用Ⅰ〔データの可視化〕 / 担当: 小野原彩香

目標:
  1. シルエット係数を計算し、クラスタごとの横棒グラフで可視化する
  2. k=2〜8 でシルエットスコアを比較し、折れ線グラフで最適 k を検討する
  3. ブートストラップ再サンプリングで Jaccard 係数を計算し、安定性を箱ひげ図で可視化する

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
import matplotlib.cm as cm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples

# shared_data.py が一階層上にある場合のパス解決
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared_data import load_data

# 日本語フォント設定
matplotlib.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro",
                                      "Yu Gothic", "Meiryo", "sans-serif"]
matplotlib.rcParams["axes.unicode_minus"] = False

# 乱数シード（再現性確保）
SEED = 42

# 特徴量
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

# ブートストラップ設定
N_BOOTSTRAP = 100      # 再サンプリング回数
BOOTSTRAP_FRAC = 0.8   # 各回でサンプリングする割合


# ──────────────────────────────────────────────
# 1. データ準備（第07回と同じ前処理）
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
    agg = df.groupby("location_id")[FEATURE_COLS].mean()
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
        標準化済み特徴量行列。
    scaler : StandardScaler
        フィット済みスケーラー。
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(agg[FEATURE_COLS].values)
    return X_scaled, scaler


# ──────────────────────────────────────────────
# 2. シルエットプロット（特定の k に対して）
# ──────────────────────────────────────────────

def plot_silhouette(X: np.ndarray, k: int, ax: plt.Axes) -> float:
    """
    指定した k で k-means を実行し、シルエットプロットを ax に描画する。

    Parameters
    ----------
    X : np.ndarray
        標準化済み特徴量行列。
    k : int
        クラスタ数。
    ax : plt.Axes
        描画先の Axes オブジェクト。

    Returns
    -------
    float
        全体のシルエットスコア（平均値）。
    """
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    labels = km.fit_predict(X)
    score = silhouette_score(X, labels)
    sample_scores = silhouette_samples(X, labels)

    cmap = matplotlib.colormaps["tab10"].resampled(k)
    y_lower = 10

    for cluster_id in range(k):
        # クラスタ内の係数を降順ソート
        cluster_scores = np.sort(sample_scores[labels == cluster_id])[::-1]
        size = len(cluster_scores)
        y_upper = y_lower + size

        color = cmap(cluster_id)
        ax.barh(
            y=np.arange(y_lower, y_upper),
            width=cluster_scores,
            height=1.0,
            color=color,
            alpha=0.8,
            label=f"クラスタ {cluster_id} (n={size})"
        )
        # クラスタ番号をバーの中央に表示
        ax.text(-0.05, y_lower + size / 2, str(cluster_id),
                ha="right", va="center", fontsize=8)
        y_lower = y_upper + 5  # クラスタ間の隙間

    # 平均値の垂直線
    ax.axvline(x=score, color="red", linestyle="--", linewidth=1.5,
               label=f"平均 s={score:.3f}")
    ax.set_xlabel("シルエット係数 s(i)")
    ax.set_ylabel("クラスタ（地点）")
    ax.set_title(f"シルエットプロット（k={k}）")
    ax.set_xlim([-0.3, 1.0])
    ax.set_yticks([])
    ax.legend(fontsize=7, loc="lower right")
    return score


def plot_silhouette_panels(X: np.ndarray, k_list: list[int]) -> None:
    """
    複数の k について横並びでシルエットプロットを表示する。

    Parameters
    ----------
    X : np.ndarray
        標準化済み特徴量行列。
    k_list : list[int]
        表示する k の一覧。
    """
    n = len(k_list)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 6))
    if n == 1:
        axes = [axes]
    for ax, k in zip(axes, k_list):
        plot_silhouette(X, k, ax)
    fig.suptitle("シルエットプロット比較", fontsize=13, y=1.01)
    fig.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "silhouette_panels.png"),
                dpi=150, bbox_inches="tight")
    plt.show()
    print("[保存] silhouette_panels.png")


# ──────────────────────────────────────────────
# 3. k=2〜8 シルエットスコア折れ線グラフ
# ──────────────────────────────────────────────

def compute_silhouette_scores(X: np.ndarray, k_range: range) -> list[float]:
    """
    各 k に対してシルエットスコアを計算して返す。

    Parameters
    ----------
    X : np.ndarray
        標準化済み特徴量行列。
    k_range : range
        試すクラスタ数の範囲（2 以上）。

    Returns
    -------
    list[float]
        k_range の各 k に対応するシルエットスコアのリスト。
    """
    scores = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        labels = km.fit_predict(X)
        scores.append(silhouette_score(X, labels))
    return scores


def plot_silhouette_vs_k(k_range: range, scores: list[float]) -> None:
    """
    k とシルエットスコアの折れ線グラフを表示する。

    Parameters
    ----------
    k_range : range
        クラスタ数の範囲。
    scores : list[float]
        対応するシルエットスコアのリスト。
    """
    best_k = list(k_range)[int(np.argmax(scores))]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(k_range), scores, marker="o", color="steelblue", linewidth=2)
    ax.axvline(x=best_k, color="tomato", linestyle="--", linewidth=1.5,
               label=f"最大スコア k={best_k}  (s={max(scores):.3f})")
    ax.set_xlabel("クラスタ数 k")
    ax.set_ylabel("シルエットスコア（平均）")
    ax.set_title("シルエットスコア vs クラスタ数 k")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "silhouette_vs_k.png"),
                dpi=150, bbox_inches="tight")
    plt.show()
    print(f"[保存] silhouette_vs_k.png  （最大スコアの k={best_k}）")


# ──────────────────────────────────────────────
# 4. ブートストラップ安定性評価（Jaccard係数）
# ──────────────────────────────────────────────

def _jaccard(labels_a: np.ndarray, labels_b: np.ndarray,
             idx_a: np.ndarray, idx_b: np.ndarray,
             n_total: int) -> float:
    """
    2 回のクラスタリング結果のクラスタ対応を取り、
    ベストマッチの Jaccard 係数の平均を返す（内部ユーティリティ）。

    2 回のサンプルが異なるインデックスを持つため、共通インデックスのみで比較する。

    Parameters
    ----------
    labels_a : np.ndarray
        1 回目のクラスタリングラベル（サブサンプル分）。
    labels_b : np.ndarray
        2 回目のクラスタリングラベル（サブサンプル分）。
    idx_a : np.ndarray
        1 回目のサブサンプルのインデックス。
    idx_b : np.ndarray
        2 回目のサブサンプルのインデックス。
    n_total : int
        全地点数（0-based インデックス範囲の参照用）。

    Returns
    -------
    float
        ベストマッチ Jaccard 係数の全クラスタ平均。
    """
    # 共通インデックスで比較
    common = np.intersect1d(idx_a, idx_b)
    if len(common) == 0:
        return 0.0

    # 共通インデックスに対応するラベルを取得
    def get_labels_at(idx, labels, sub_idx):
        # sub_idx[i] が common[j] と一致する行を探す
        mapping = {s: l for s, l in zip(sub_idx, labels)}
        return np.array([mapping[c] for c in common])

    la = get_labels_at(idx_a, labels_a, idx_a)
    lb = get_labels_at(idx_b, labels_b, idx_b)

    k = max(la.max(), lb.max()) + 1
    jaccards = []
    for ci in range(k):
        set_a = set(np.where(la == ci)[0])
        best_j = 0.0
        for cj in range(k):
            set_b = set(np.where(lb == cj)[0])
            inter = len(set_a & set_b)
            union = len(set_a | set_b)
            if union > 0:
                best_j = max(best_j, inter / union)
        jaccards.append(best_j)
    return float(np.mean(jaccards))


def bootstrap_stability(X: np.ndarray, k: int,
                        n_bootstrap: int = N_BOOTSTRAP,
                        frac: float = BOOTSTRAP_FRAC) -> list[float]:
    """
    ブートストラップ再サンプリングで k-means の安定性を評価する。

    各ブートストラップ反復で以下を実行する:
      1. データからランダムにサブサンプル（frac 割合）を2回独立に抽出
      2. 各サブサンプルで k-means を実行
      3. 共通インデックス上でクラスタ対応の Jaccard 係数を計算

    Parameters
    ----------
    X : np.ndarray
        標準化済み特徴量行列。
    k : int
        クラスタ数。
    n_bootstrap : int
        再サンプリング回数。
    frac : float
        各回でサンプリングする割合（0 < frac < 1）。

    Returns
    -------
    list[float]
        各ブートストラップ反復の Jaccard 係数リスト（長さ n_bootstrap）。
    """
    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    n_sub = max(2, int(n * frac))
    jaccards = []

    for _ in range(n_bootstrap):
        idx_a = rng.choice(n, size=n_sub, replace=False)
        idx_b = rng.choice(n, size=n_sub, replace=False)
        Xa = X[idx_a]
        Xb = X[idx_b]

        km_a = KMeans(n_clusters=k, random_state=int(rng.integers(0, 10000)),
                      n_init=5)
        km_b = KMeans(n_clusters=k, random_state=int(rng.integers(0, 10000)),
                      n_init=5)
        la = km_a.fit_predict(Xa)
        lb = km_b.fit_predict(Xb)

        j = _jaccard(la, lb, idx_a, idx_b, n)
        jaccards.append(j)

    return jaccards


def plot_stability_boxplot(stability_dict: dict[int, list[float]]) -> None:
    """
    各 k に対する Jaccard 係数の分布を箱ひげ図で表示する。

    Parameters
    ----------
    stability_dict : dict[int, list[float]]
        キーが k、値が Jaccard 係数リストの辞書。
    """
    k_vals = sorted(stability_dict.keys())
    data = [stability_dict[k] for k in k_vals]

    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, tick_labels=[str(k) for k in k_vals],
                    patch_artist=True, notch=False)

    cmap = matplotlib.colormaps["tab10"].resampled(len(k_vals))
    for patch, color_idx in zip(bp["boxes"], range(len(k_vals))):
        patch.set_facecolor(cmap(color_idx))
        patch.set_alpha(0.6)

    # 安定とみなす目安ライン
    ax.axhline(y=0.75, color="tomato", linestyle="--", linewidth=1.5,
               label="安定目安 (Jaccard=0.75)")
    ax.set_xlabel("クラスタ数 k")
    ax.set_ylabel("Jaccard 係数")
    ax.set_title(f"ブートストラップ安定性評価（{N_BOOTSTRAP}回再サンプリング）")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(__file__), "stability_boxplot.png"),
                dpi=150, bbox_inches="tight")
    plt.show()
    print("[保存] stability_boxplot.png")


# ──────────────────────────────────────────────
# 5. 総合評価サマリ
# ──────────────────────────────────────────────

def print_evaluation_summary(k_range: range,
                             sil_scores: list[float],
                             stability_dict: dict[int, list[float]]) -> None:
    """
    シルエットスコアと安定性（Jaccard中央値）を k ごとに表形式で表示する。

    Parameters
    ----------
    k_range : range
        クラスタ数の範囲。
    sil_scores : list[float]
        各 k のシルエットスコア。
    stability_dict : dict[int, list[float]]
        各 k の Jaccard 係数リスト。
    """
    print("\n=== 総合評価サマリ ===")
    print(f"{'k':>4}  {'シルエット':>12}  {'Jaccard中央値':>14}  {'Jaccard最小値':>14}")
    print("-" * 50)
    for k, s in zip(k_range, sil_scores):
        jac = stability_dict.get(k, [])
        med = np.median(jac) if jac else float("nan")
        mn = np.min(jac) if jac else float("nan")
        print(f"{k:>4}  {s:>12.3f}  {med:>14.3f}  {mn:>14.3f}")


# ──────────────────────────────────────────────
# ヒント辞書
# ──────────────────────────────────────────────

HINTS = {
    1: [
        # L1: 方向性のみ
        "シルエットパネル図で各クラスタのバーの長さ（係数の大きさ）とばらつきを比べてください。\n"
        "どちらの k でクラスタのバーが均等に長いかを視覚的に確認します。",
        # L2: 使うべきAPIや手順
        "silhouette_samples(X, labels) は各サンプルのシルエット係数（-1〜1）を返します。\n"
        "クラスタごとに係数を降順ソートし barh で描画することで、\n"
        "バーの長さがクラスタ内の凝集性を、ばらつきが均質性を表します。",
        # L3: コードの断片
        "from sklearn.metrics import silhouette_samples, silhouette_score\n"
        "km = KMeans(n_clusters=k, random_state=SEED, n_init=10)\n"
        "labels = km.fit_predict(X)\n"
        "sample_scores = silhouette_samples(X, labels)\n"
        "avg_score = silhouette_score(X, labels)\n"
        "print(f'k={k}: 平均シルエット={avg_score:.3f}')\n"
        "# クラスタ0のスコア分布\n"
        "print(sample_scores[labels == 0].describe() if hasattr(sample_scores[labels==0], 'describe')\n"
        "      else np.sort(sample_scores[labels==0])[::-1])",
    ],
    2: [
        # L1: 方向性のみ
        "シルエット係数が負（s < 0）のサンプルは、他のクラスタのほうが近い「誤分類気味」の地点です。\n"
        "その地点の特徴量や場所種別を確認してみましょう。",
        # L2: 使うべきAPIや手順
        "silhouette_samples() の返り値を agg DataFrame に列として追加し、\n"
        "s < 0 でフィルタリングすると負の地点の属性を確認できます。\n"
        "agg['silhouette'] = silhouette_samples(X, labels) とした後で\n"
        "agg[agg['silhouette'] < 0] を表示してください。",
        # L3: コードの断片
        "km = KMeans(n_clusters=5, random_state=SEED, n_init=10)\n"
        "labels = km.fit_predict(X_scaled)\n"
        "sample_scores = silhouette_samples(X_scaled, labels)\n"
        "\n"
        "agg_check = agg.copy()\n"
        "agg_check['cluster'] = labels\n"
        "agg_check['silhouette'] = sample_scores\n"
        "\n"
        "negative = agg_check[agg_check['silhouette'] < 0]\n"
        "print(negative[['place_type', 'cluster', 'silhouette'] + FEATURE_COLS])",
    ],
    3: [
        # L1: 方向性のみ
        "エルボー法（慣性の変化）とシルエットスコア（クラスタ品質）は異なる指標なので、\n"
        "最適 k が一致しないことがあります。その理由を考察してください。",
        # L2: 使うべきAPIや手順
        "エルボー法: KMeans の inertia_（クラスタ内二乗距離和）が急落する点が最適 k の目安。\n"
        "シルエット: silhouette_score が最大になる k が候補（決め手ではありません）。\n"
        "2つが異なる場合、データの形状（非球形・サイズ不均等）などが原因のことがあります。",
        # L3: コードの断片
        "# 第07回の inertias と今回の sil_scores を並べて比較\n"
        "k_range = range(2, 9)\n"
        "inertias = [KMeans(n_clusters=k, random_state=SEED, n_init=10).fit(X_scaled).inertia_\n"
        "            for k in k_range]\n"
        "sil_scores = compute_silhouette_scores(X_scaled, k_range)\n"
        "\n"
        "for k, ine, sil in zip(k_range, inertias, sil_scores):\n"
        "    print(f'k={k}: inertia={ine:.1f}, silhouette={sil:.3f}')",
    ],
    4: [
        # L1: 方向性のみ
        "安定性箱ひげ図で Jaccard 中央値が 0.75 を下回る k を探してください。\n"
        "安定性が低い k を採用すると、実行ごとに異なるクラスタが現れる可能性があります。",
        # L2: 使うべきAPIや手順
        "bootstrap_stability(X, k) は N_BOOTSTRAP 回の Jaccard 係数リストを返します。\n"
        "np.median(jaccards) が 0.75 未満の k は、目安として「不安定」と見ます（0.75 は絶対的な基準ではありません）。\n"
        "不安定な k では、データの微小な変化でクラスタの構成が大きく変わるリスクがあります。",
        # L3: コードの断片
        "for k in range(2, 9):\n"
        "    jaccards = bootstrap_stability(X_scaled, k)\n"
        "    med = np.median(jaccards)\n"
        "    flag = '⚠️ 不安定' if med < 0.75 else '✅ 安定'\n"
        "    print(f'k={k}: Jaccard中央値={med:.3f}  {flag}')",
    ],
    5: [
        # L1: 方向性のみ
        "BOOTSTRAP_FRAC を変えると、各回でサンプリングするデータ量が変わります。\n"
        "frac が小さいほどサブサンプルが小さく、ランダム性が増してどう変わるか考えてみましょう。",
        # L2: 使うべきAPIや手順
        "bootstrap_stability(X, k, frac=0.5) と bootstrap_stability(X, k, frac=0.9) を呼び出し、\n"
        "箱ひげ図を並べて比較してください。\n"
        "frac が小さいと共通インデックスが減り Jaccard の推定が不安定になります。\n"
        "frac が大きいと再現性が高まりますが、独立性が低下します。",
        # L3: コードの断片
        "fig, axes = plt.subplots(1, 2, figsize=(12, 5))\n"
        "for ax, frac in zip(axes, [0.5, 0.9]):\n"
        "    data = {k: bootstrap_stability(X_scaled, k, frac=frac) for k in range(2, 9)}\n"
        "    ax.boxplot(list(data.values()), tick_labels=[str(k) for k in data])\n"
        "    ax.axhline(0.75, color='tomato', linestyle='--')\n"
        "    ax.set_title(f'frac={frac}')\n"
        "    ax.set_xlabel('k')\n"
        "    ax.set_ylabel('Jaccard係数')\n"
        "plt.tight_layout()\n"
        "plt.show()",
    ],
}


# ──────────────────────────────────────────────
# 自動チェック
# ──────────────────────────────────────────────

def build_checks(sil_scores=None, stability_dict=None, k_range=None):
    """
    シルエット分析とブートストラップ安定性評価の自動チェックリストを返す。

    Parameters
    ----------
    sil_scores : list[float], optional
        各 k のシルエットスコアリスト。
    stability_dict : dict[int, list[float]], optional
        各 k の Jaccard 係数リスト辞書。
    k_range : range, optional
        クラスタ数の範囲。

    Returns
    -------
    list of (str, bool, str)
        (説明, 合否, 失敗時アドバイス) のタプルリスト。
    """
    out_dir = os.path.dirname(__file__)
    checks = []

    # PNG ファイル存在チェック
    for fname in ["silhouette_panels.png", "silhouette_vs_k.png", "stability_boxplot.png"]:
        p = os.path.join(out_dir, fname)
        checks.append((
            f"{fname} が生成されている",
            os.path.isfile(p) and os.path.getsize(p) > 0,
            f"`python exercise.py` を実行して {fname} を生成してください",
        ))

    # シルエットスコアの範囲チェック（-1〜1）
    if sil_scores is not None:
        all_valid = all(-1.0 <= s <= 1.0 for s in sil_scores)
        checks.append((
            "シルエットスコアがすべて -1〜1 の範囲にある",
            all_valid,
            "silhouette_score() の入力（X と labels）が正しいか確認してください",
        ))
        # 少なくとも1つは正のスコアがあるか
        any_positive = any(s > 0 for s in sil_scores)
        checks.append((
            "シルエットスコアに正の値が含まれている",
            any_positive,
            "クラスタリングが正常に機能していない可能性があります。データと k を確認してください",
        ))

    # シルエットスコアの k 数チェック
    if sil_scores is not None and k_range is not None:
        checks.append((
            f"シルエットスコアが {len(list(k_range))} 個計算されている（k={list(k_range)[0]}〜{list(k_range)[-1]}）",
            len(sil_scores) == len(list(k_range)),
            f"compute_silhouette_scores(X_scaled, range({list(k_range)[0]}, {list(k_range)[-1]+1})) を確認してください",
        ))

    # ブートストラップ安定性チェック
    if stability_dict is not None:
        all_valid_jac = all(
            all(-0.001 <= j <= 1.001 for j in jlist)
            for jlist in stability_dict.values()
            if jlist
        )
        checks.append((
            "Jaccard 係数がすべて 0〜1 の範囲にある",
            all_valid_jac,
            "bootstrap_stability() の実装を確認してください（Jaccard は 0 以上 1 以下）",
        ))
        # N_BOOTSTRAP 回分のデータが揃っているか
        correct_count = all(
            len(jlist) == N_BOOTSTRAP
            for jlist in stability_dict.values()
        )
        checks.append((
            f"各 k で Jaccard 係数が {N_BOOTSTRAP} 個計算されている",
            correct_count,
            f"bootstrap_stability(X, k, n_bootstrap={N_BOOTSTRAP}) が正しく実行されているか確認してください",
        ))

    return checks


# ──────────────────────────────────────────────
# 演習問題
# ──────────────────────────────────────────────

EXERCISES = """
============================================================
  演習問題（第08回）
============================================================

【問1】シルエットパネル図（k=3, 5 の比較）を見て、
       各クラスタの「バーの長さ」と「ばらつき」を比較してください。
       どちらの k でクラスタ品質が均質に高いですか？

【問2】シルエット係数が負（s < 0）の地点が存在する場合、
       それはどのような状態を意味しますか？
       その地点の place_type や特徴量を確認してください。
       （ヒント: silhouette_samples の結果を agg に結合する）

【問3】シルエットスコア折れ線グラフと第07回のエルボープロットを
       並べて見てください。2 つのグラフが「最適 k」として指す値は
       一致していますか？一致しない場合の理由を考察してください。

【問4】安定性箱ひげ図で Jaccard 中央値が 0.75 を下回る k はありますか？
       そのような k を採用した場合、分析結果の再現性にどのような
       リスクがありますか？

【問5】ブートストラップのサンプリング割合（BOOTSTRAP_FRAC）を
       0.5 と 0.9 に変えて安定性を再評価してください。
       frac が変わると Jaccard 係数の分布はどのように変化しますか？
       なぜそうなるか直感的に説明してください。

============================================================
"""


# ──────────────────────────────────────────────
# メイン実行ブロック
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第08回 演習: クラスタリングの安定性評価（シルエット分析 + ブートストラップ）")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        print("=== 第08回 クラスタリングの安定性評価 ===\n")

        # 1. データ準備
        print("[1/5] データ読み込みと集計...")
        agg = load_and_aggregate()
        X_scaled, _ = scale_features(agg)
        print(f"  地点数: {X_scaled.shape[0]}, 特徴量数: {X_scaled.shape[1]}")

        # 2. シルエットパネル（k=3 と k=5 を比較）
        print("\n[2/5] シルエットプロット（k=3, 5）...")
        plot_silhouette_panels(X_scaled, k_list=[3, 5])

        # 3. k=2〜8 シルエットスコア折れ線
        print("\n[3/5] シルエットスコア vs k（k=2〜8）...")
        k_range = range(2, 9)
        sil_scores = compute_silhouette_scores(X_scaled, k_range)
        plot_silhouette_vs_k(k_range, sil_scores)

        for k, s in zip(k_range, sil_scores):
            print(f"  k={k}: シルエットスコア = {s:.3f}")

        # 4. ブートストラップ安定性評価（k=2〜8）
        print(f"\n[4/5] ブートストラップ安定性評価（{N_BOOTSTRAP}回 × k=2〜8）...")
        print("  ※ 地点数50のためサンプルサイズが小さく、計算は数秒で完了します")
        stability_dict: dict[int, list[float]] = {}
        for k in k_range:
            jaccards = bootstrap_stability(X_scaled, k)
            stability_dict[k] = jaccards
            med = np.median(jaccards)
            print(f"  k={k}: Jaccard 中央値 = {med:.3f}")

        plot_stability_boxplot(stability_dict)

        # 5. 総合サマリ
        print("\n[5/5] 総合評価サマリ...")
        print_evaluation_summary(k_range, sil_scores, stability_dict)

        # 演習問題表示
        print(EXERCISES)

        if args.check:
            run_checks(build_checks(
                sil_scores=sil_scores,
                stability_dict=stability_dict,
                k_range=k_range,
            ))

    except Exception as e:
        explain_error(e)
