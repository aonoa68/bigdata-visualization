"""
第9回 演習: PLS回帰とVIPスコアによる特徴量重要度の可視化
=========================================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香
対象: 大学3年生

学習目標:
  1. PLS回帰モデルを構築し、潜在変数の意味を理解する
  2. VIPスコアを手動計算し、感情に影響を与える特徴量を特定する
  3. 予測性能を散布図で可視化する
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

# 日本語フォント設定（macOS）
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False

# ===================================================================
# データ読み込み
# ===================================================================

def load_data() -> pd.DataFrame:
    """
    共有データを読み込む。
    shared_data.py が同じ講義資料ディレクトリにあることを前提とする。
    見つからない場合はサンプルデータを生成する。

    Returns
    -------
    pd.DataFrame
        都市空間×感情データフレーム
    """
    # shared_data.py は1つ上のディレクトリ（講義資料/）にある
    shared_data_dir = Path(__file__).parent.parent
    sys.path.insert(0, str(shared_data_dir))
    try:
        from shared_data import load_data as _load
        return _load()
    except ImportError:
        print("shared_data が見つかりません。サンプルデータを生成します。")
        return generate_sample_data()


def generate_sample_data(n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    shared_data が利用できない場合のフォールバック用サンプルデータを生成する。

    Parameters
    ----------
    n_samples : int
        生成するサンプル数
    seed : int
        乱数シード

    Returns
    -------
    pd.DataFrame
        サンプルデータ
    """
    rng = np.random.default_rng(seed)
    green_ratio = rng.uniform(0, 1, n_samples)
    noise_level = rng.uniform(35, 80, n_samples)
    crowd_density = rng.uniform(0, 1, n_samples)
    temperature = rng.uniform(5, 30, n_samples)
    pm25 = rng.uniform(5, 40, n_samples)

    # 幸福感スコア: 緑が多く、静かで、混雑が少ないほど高い（線形 + ノイズ）
    happiness_score = (
        5.0
        + 2.0 * green_ratio
        - 0.03 * noise_level
        - 1.0 * crowd_density
        + 0.02 * temperature
        - 0.01 * pm25
        + rng.normal(0, 0.5, n_samples)
    )
    happiness_score = np.clip(happiness_score, 0, 10)

    sentiment_score = (happiness_score - 5) / 5 + rng.normal(0, 0.05, n_samples)
    sentiment_score = np.clip(sentiment_score, -1, 1)

    return pd.DataFrame({
        "temperature": temperature,
        "noise_level": noise_level,
        "green_ratio": green_ratio,
        "crowd_density": crowd_density,
        "pm25": pm25,
        "happiness_score": happiness_score,
        "sentiment_score": sentiment_score,
    })


# ===================================================================
# PLS回帰の実行
# ===================================================================

FEATURE_COLS = ["temperature", "noise_level", "green_ratio", "crowd_density", "pm25"]
FEATURE_LABELS = ["気温", "騒音レベル", "緑化率", "混雑度", "PM2.5"]
TARGET_COL = "happiness_score"  # happiness_score または sentiment_score を切り替えて試せる


def prepare_arrays(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    データフレームからX・y配列を作成し、欠損行を除去する。

    Parameters
    ----------
    df : pd.DataFrame
        入力データ
    feature_cols : list[str]
        説明変数の列名リスト
    target_col : str
        目的変数の列名

    Returns
    -------
    X : np.ndarray, shape (n, p)
    y : np.ndarray, shape (n,)
    """
    cols = feature_cols + [target_col]
    sub = df[cols].dropna()
    X = sub[feature_cols].values.astype(float)
    y = sub[target_col].values.astype(float)
    return X, y


def fit_pls(
    X: np.ndarray,
    y: np.ndarray,
    n_components: int = 3,
) -> tuple[PLSRegression, np.ndarray, np.ndarray]:
    """
    PLSRegressionを標準化後に学習し、モデルと前処理済み配列を返す。

    Parameters
    ----------
    X : np.ndarray
        説明変数（生スケール）
    y : np.ndarray
        目的変数
    n_components : int
        潜在変数（PLS成分）の数

    Returns
    -------
    pls : PLSRegression
        学習済みモデル
    X_scaled : np.ndarray
        標準化後の説明変数
    y : np.ndarray
        そのままの目的変数
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pls = PLSRegression(n_components=n_components, scale=False)
    pls.fit(X_scaled, y)
    return pls, X_scaled, y


# ===================================================================
# VIPスコアの手動計算
# ===================================================================

def compute_vip(pls: PLSRegression, X_scaled: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    VIPスコア（Variable Importance in Projection）を手動計算する。

    定義式:
        VIP_j = sqrt( p * sum_k( w_kj^2 * R2_k ) / R2_total )

    ここで:
        p        : 特徴量の数
        w_kj     : 第k成分における特徴量jのX重みベクトル（正規化済み）
        R2_k     : 第k成分がyの分散を説明する割合
        R2_total : 全成分のR2の合計

    解釈:
        VIP > 1  → その特徴量はモデルに「重要」と見なす（経験則。検定ではない）
        VIP < 0.8 → 寄与が小さいと見なされることが多い（目安）

    Parameters
    ----------
    pls : PLSRegression
        学習済みPLSモデル
    X_scaled : np.ndarray, shape (n, p)
        標準化済み説明変数
    y : np.ndarray, shape (n,)
        目的変数

    Returns
    -------
    vip : np.ndarray, shape (p,)
        各特徴量のVIPスコア
    """
    # --- w: X重みベクトル (p × n_components)
    # pls.x_weights_ の shape は (p, n_components)
    W = pls.x_weights_  # (p, n_components)

    # --- 各成分を正規化（列方向にL2ノルム=1に揃える）
    W_norm = W / np.linalg.norm(W, axis=0, keepdims=True)  # (p, n_components)

    # --- 各成分k の yの分散説明量 R2_k を計算
    # T: X得点行列 (n, n_components)
    T = pls.x_scores_  # (n, n_components)

    # y の平均からの偏差
    y_mean = np.mean(y)
    SS_total = np.sum((y - y_mean) ** 2)

    n_components = W.shape[1]
    R2_k = np.zeros(n_components)

    for k in range(n_components):
        # 各成分のy回帰係数（内積モデル）
        t_k = T[:, k]
        b_k = np.dot(t_k, y) / np.dot(t_k, t_k)
        y_hat_k = b_k * t_k
        SS_k = np.sum(y_hat_k ** 2)  # この成分が説明するSS
        R2_k[k] = SS_k

    R2_total = np.sum(R2_k)
    p = W.shape[0]

    # --- VIPスコア計算本体
    # VIP_j = sqrt( p * sum_k( w_kj^2 * R2_k ) / R2_total )
    vip = np.sqrt(
        p * np.sum((W_norm ** 2) * R2_k[np.newaxis, :], axis=1) / R2_total
    )
    return vip


# ===================================================================
# 可視化
# ===================================================================

def plot_vip(
    vip: np.ndarray,
    feature_labels: list[str],
    threshold: float = 1.0,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    VIPスコアの横棒グラフを描画する。VIP > threshold の特徴量を橙色で強調する。

    Parameters
    ----------
    vip : np.ndarray
        VIPスコア配列
    feature_labels : list[str]
        特徴量の表示名（日本語可）
    threshold : float
        重要特徴量の判定閾値（デフォルト 1.0）
    ax : plt.Axes or None
        描画先。Noneなら新規作成。

    Returns
    -------
    ax : plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    # VIPの降順にソート
    order = np.argsort(vip)
    vip_sorted = vip[order]
    labels_sorted = [feature_labels[i] for i in order]
    colors = ["#E87722" if v >= threshold else "#5B9BD5" for v in vip_sorted]

    bars = ax.barh(labels_sorted, vip_sorted, color=colors, edgecolor="white")
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.2, label=f"閾値 VIP={threshold}")

    # 値ラベルを各バーの右端に付ける
    for bar, val in zip(bars, vip_sorted):
        ax.text(
            val + 0.02, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}", va="center", fontsize=9
        )

    important_patch = mpatches.Patch(color="#E87722", label=f"VIP が閾値以上 (VIP ≥ {threshold})")
    minor_patch = mpatches.Patch(color="#5B9BD5", label=f"それ以外 (VIP < {threshold})")
    ax.legend(handles=[important_patch, minor_patch, ax.lines[0]], loc="lower right", fontsize=8)

    ax.set_xlabel("VIPスコア", fontsize=11)
    ax.set_title("VIPスコア（目的変数への寄与度）", fontsize=13)
    ax.set_xlim(0, max(vip_sorted) * 1.2)
    return ax


def plot_predicted_vs_actual(
    pls: PLSRegression,
    X_scaled: np.ndarray,
    y: np.ndarray,
    target_label: str = "幸福感スコア",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    予測値 vs 実測値の散布図を描画する。

    Parameters
    ----------
    pls : PLSRegression
        学習済みモデル
    X_scaled : np.ndarray
        標準化済み説明変数
    y : np.ndarray
        実測値
    target_label : str
        軸ラベルに使う目的変数名
    ax : plt.Axes or None

    Returns
    -------
    ax : plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    y_pred = pls.predict(X_scaled).ravel()
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    ax.scatter(y, y_pred, alpha=0.4, s=20, color="#5B9BD5", edgecolors="none")

    lim_min = min(y.min(), y_pred.min()) - 0.3
    lim_max = max(y.max(), y_pred.max()) + 0.3
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "r--", linewidth=1.0, label="完全予測線")

    ax.set_xlabel(f"実測値（{target_label}）", fontsize=11)
    ax.set_ylabel(f"予測値（{target_label}）", fontsize=11)
    ax.set_title("予測値 vs 実測値", fontsize=13)
    ax.legend(fontsize=9)
    ax.text(
        0.05, 0.92, f"R² = {r2:.3f}\nRMSE = {rmse:.3f}",
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8)
    )
    return ax


# ===================================================================
# メイン実行
# ===================================================================

def main() -> None:
    """演習スクリプトのメインルーティン。"""

    # --- データ準備
    df = load_data()
    print(f"データ読み込み完了: {len(df)} 行, {df.shape[1]} 列")

    X, y = prepare_arrays(df, FEATURE_COLS, TARGET_COL)
    print(f"説明変数: {FEATURE_COLS}")
    print(f"目的変数: {TARGET_COL}  (サンプル数={len(y)})")

    # --- PLS回帰の学習
    n_components = 3
    pls, X_scaled, y = fit_pls(X, y, n_components=n_components)
    print(f"\nPLS回帰 (n_components={n_components}) 完了")
    print(f"  X 重みベクトル (x_weights_) shape: {pls.x_weights_.shape}")
    print(f"  X 得点行列 (x_scores_) shape: {pls.x_scores_.shape}")

    # --- VIPスコアの計算
    vip = compute_vip(pls, X_scaled, y)
    print("\n--- VIPスコア ---")
    for label, score in zip(FEATURE_LABELS, vip):
        mark = " ← VIP ≥ 1" if score >= 1.0 else ""
        print(f"  {label:10s}: {score:.3f}{mark}")

    # --- 予測性能の確認
    y_pred = pls.predict(X_scaled).ravel()
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    print(f"\n予測性能: R²={r2:.3f}, RMSE={rmse:.3f}")

    # --- 可視化
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("第9回 PLS回帰とVIPスコア", fontsize=14, fontweight="bold")

    plot_vip(vip, FEATURE_LABELS, threshold=1.0, ax=axes[0])
    plot_predicted_vs_actual(pls, X_scaled, y, target_label="幸福感スコア", ax=axes[1])

    plt.tight_layout()
    out_path = Path(__file__).parent / "exercise_output.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n図を保存しました: {out_path}")
    plt.show()


# ===================================================================
# 演習問題
# ===================================================================
"""
【演習問題】 以下の問いに答えてください。

Q1. n_components を 1, 2, 3, 5 と変えて R² の変化を確認してください。
    何成分で十分な精度が得られますか？ その理由を考えてください。

Q2. TARGET_COL を "sentiment_score" に変更して再実行してください。
    VIPスコアの順位は happiness_score の場合と変わりましたか？
    変化があった特徴量について考察してください。

Q3. VIPスコアが最も高い特徴量を散布図（その特徴量 vs happiness_score）で確認し、
    線形関係の強さを Pearson 相関係数で定量化してください。
    （ヒント: np.corrcoef または scipy.stats.pearsonr を使用）

Q4. VIPスコアの計算式 VIP_j = sqrt(p * sum_k(w_kj^2 * R2_k) / R2_total) において、
    各変数が何を意味するか、自分の言葉で説明してください。

Q5. PCAとPLS回帰の違いを「教師なし/教師あり」「分散最大化/共分散最大化」
    のキーワードを使って2〜3文で説明してください。
"""


# ===================================================================
# ヒント辞書
# ===================================================================

HINTS = {
    1: [
        # L1: 方向性
        "n_components を 1, 2, 3, 5 と変えて fit_pls() を呼び直し、"
        "pls.predict() の結果から r2_score を計算してみましょう。",
        # L2: 使うべきAPIや手順
        "fit_pls(X, y, n_components=k) で k を変えてループを組みます。\n"
        "各反復で y_pred = pls.predict(X_scaled).ravel() → r2_score(y, y_pred) を計算し、\n"
        "リストに追記してから matplotlib で折れ線グラフを描きましょう。",
        # L3: コードの断片
        "r2_list = []\n"
        "for k in [1, 2, 3, 5]:\n"
        "    pls_k, X_sc, y_ = fit_pls(X, y, n_components=k)\n"
        "    y_pred = pls_k.predict(X_sc).ravel()\n"
        "    r2_list.append(r2_score(y_, y_pred))\n"
        "plt.plot([1,2,3,5], r2_list, 'o-')",
    ],
    2: [
        # L1: 方向性
        "TARGET_COL を 'sentiment_score' に変更して再実行し、"
        "VIPスコアの上位特徴量が変わるかを確認してください。",
        # L2: 使うべきAPIや手順
        "スクリプト上部の TARGET_COL = 'happiness_score' を\n"
        "'sentiment_score' に書き換えて main() を呼び出すだけです。\n"
        "両方の vip 配列を並べて比較するには np.column_stack や pd.DataFrame を使いましょう。",
        # L3: コードの断片
        "for target in ['happiness_score', 'sentiment_score']:\n"
        "    X_, y_ = prepare_arrays(df, FEATURE_COLS, target)\n"
        "    pls_, X_sc, y_ = fit_pls(X_, y_)\n"
        "    vip_ = compute_vip(pls_, X_sc, y_)\n"
        "    print(target, dict(zip(FEATURE_LABELS, vip_.round(3))))",
    ],
    3: [
        # L1: 方向性
        "VIPスコアが最大の特徴量と happiness_score の散布図を描き、"
        "Pearson 相関係数で線形関係の強さを数値化してください。",
        # L2: 使うべきAPIや手順
        "np.argmax(vip) で最重要特徴量のインデックスを取得します。\n"
        "相関係数は np.corrcoef(X[:, idx], y)[0, 1] または\n"
        "scipy.stats.pearsonr(X[:, idx], y) で求められます。",
        # L3: コードの断片
        "from scipy.stats import pearsonr\n"
        "best_idx = np.argmax(vip)\n"
        "r, p = pearsonr(X[:, best_idx], y)\n"
        "print(f'{FEATURE_LABELS[best_idx]}: r={r:.3f}, p={p:.4f}')\n"
        "plt.scatter(X[:, best_idx], y, alpha=0.4)\n"
        "plt.xlabel(FEATURE_LABELS[best_idx]); plt.ylabel(TARGET_COL)",
    ],
    4: [
        # L1: 方向性
        "compute_vip() 内の各変数（W, T, R2_k, R2_total）が"
        "VIP計算式のどの記号に対応するかをコードと数式を照らし合わせて確認してください。",
        # L2: 使うべきAPIや手順
        "pls.x_weights_ が式中の w_kj（X重み行列）です。\n"
        "pls.x_scores_ が T（X得点行列）で、y との内積から各成分の説明量 R2_k を求めています。\n"
        "VIP_j = sqrt( p * sum_k(w_kj^2 * R2_k) / R2_total ) を compute_vip() と対比してみましょう。",
        # L3: コードの断片
        "W = pls.x_weights_          # shape: (p, n_components)\n"
        "T = pls.x_scores_           # shape: (n, n_components)\n"
        "# W_norm: 各列をL2ノルムで正規化\n"
        "W_norm = W / np.linalg.norm(W, axis=0)\n"
        "# R2_k: k番目成分がyのSSを何だけ説明するか\n"
        "# b_k = (t_k . y) / (t_k . t_k);  SS_k = sum((b_k * t_k)^2)",
    ],
    5: [
        # L1: 方向性
        "PCAとPLS回帰を「教師なし/教師あり」と「分散最大化/共分散最大化」"
        "の2つの観点から対比して2〜3文で説明してください。",
        # L2: 使うべきAPIや手順
        "PCA: sklearn.decomposition.PCA — yを使わず Xの分散が最大になる方向を探す（教師なし）。\n"
        "PLS: PLSRegression — X と y の共分散が最大になる潜在変数を探す（教師あり）。\n"
        "この違いが『予測に有用な成分』を取り出せるかどうかに影響します。",
        # L3: コードの断片
        "from sklearn.decomposition import PCA\n"
        "pca = PCA(n_components=3).fit(X_scaled)         # yを使わない\n"
        "pls = PLSRegression(n_components=3).fit(X_scaled, y)  # yを使う\n"
        "# pca.explained_variance_ratio_ vs pls の R² を比較してみましょう",
    ],
}


# ===================================================================
# 自動チェック
# ===================================================================

def build_checks():
    """PLS回帰演習の自動チェックリストを返す。"""
    from pathlib import Path as _Path

    out_png = _Path(__file__).parent / "exercise_output.png"

    # VIPスコアと予測値を計算して検証用に取得
    try:
        _df = load_data()
        _X, _y = prepare_arrays(_df, FEATURE_COLS, TARGET_COL)
        _pls, _X_sc, _y = fit_pls(_X, _y, n_components=3)
        _vip = compute_vip(_pls, _X_sc, _y)
        _y_pred = _pls.predict(_X_sc).ravel()
        _data_ok = True
    except Exception:
        _vip = None
        _y_pred = None
        _data_ok = False

    return [
        # チェック1: PNGが生成されているか
        (
            "exercise_output.png が生成されている",
            out_png.exists() and out_png.stat().st_size > 0,
            "`python exercise.py` を実行して図を生成してください",
        ),
        # チェック2: VIPスコアの形状（特徴量数=5と一致するか）
        (
            "VIPスコアが特徴量数（5）分だけ計算されている",
            _data_ok and _vip is not None and len(_vip) == len(FEATURE_COLS),
            "compute_vip() の戻り値の shape を確認してください（期待: (5,)）",
        ),
        # チェック3: VIPスコアがすべて非負
        (
            "VIPスコアがすべて 0 以上である",
            _data_ok and _vip is not None and bool((_vip >= 0).all()),
            "sqrt の内部が負になっていないか compute_vip() の計算式を確認してください",
        ),
        # チェック4: VIP > 1 の特徴量が少なくとも1つ存在する
        (
            "VIP > 1.0 の重要特徴量が少なくとも1つある",
            _data_ok and _vip is not None and bool((_vip > 1.0).any()),
            "n_components や特徴量の選択を見直してください",
        ),
        # チェック5: 予測値が目的変数のスケールに収まっているか（大きくはみ出ていないか）
        (
            "予測値が実測値のスケール内に収まっている（± 5 以内）",
            _data_ok and _y_pred is not None and bool(
                (np.abs(_y_pred - _y).max()) < 5.0
            ),
            "fit_pls() の X_scaled を predict() に渡しているか確認してください",
        ),
    ]


# ===================================================================
# エントリポイント
# ===================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第09回 演習: PLS回帰とVIPスコアによる特徴量重要度の可視化")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        main()
        if args.check:
            run_checks(build_checks())
    except Exception as e:
        explain_error(e)
