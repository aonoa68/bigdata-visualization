"""
第10回 演習: PLS-DAと交差検証による分類性能の評価
====================================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香
対象: 大学3年生

学習目標:
  1. PLSRegressionをPLS-DAとして使い、場所タイプを2クラス分類する
  2. 交差検証でコンポーネント数ごとの訓練・検証精度を比較し、過学習を可視化する
  3. 混同行列・ROC曲線でモデルの分類性能を評価する
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

# 日本語フォント設定（macOS）
plt.rcParams["font.family"] = "Hiragino Sans"
plt.rcParams["axes.unicode_minus"] = False

# ===================================================================
# データ読み込み
# ===================================================================

def load_data() -> pd.DataFrame:
    """
    共有データを読み込む。
    見つからない場合はサンプルデータを生成する。

    Returns
    -------
    pd.DataFrame
        都市空間×感情データフレーム
    """
    shared_data_dir = Path(__file__).parent.parent
    sys.path.insert(0, str(shared_data_dir))
    try:
        from shared_data import load_data as _load
        return _load()
    except ImportError:
        print("shared_data が見つかりません。サンプルデータを生成します。")
        return generate_sample_data()


def generate_sample_data(n_per_class: int = 60, seed: int = 42) -> pd.DataFrame:
    """
    PLS-DA演習用のサンプルデータを生成する。

    クラス設計:
        穏やか (0): 公園・住宅地 → 騒音低め、緑化高め、混雑少なめ
        活発  (1): 駅前・商業施設 → 騒音高め、緑化低め、混雑多め

    Parameters
    ----------
    n_per_class : int
        各クラスのサンプル数
    seed : int
        乱数シード

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.default_rng(seed)

    def make_class(label: str, noise_mu: float, green_mu: float, crowd_mu: float, n: int) -> dict:
        # ノイズを大きめに設定し、過学習が見えやすいようにクラス差を縮める
        return {
            "place_type": [label] * n,
            "temperature": rng.uniform(5, 30, n),
            "noise_level": rng.normal(noise_mu, 12, n),    # std=12で重なりを作る
            "green_ratio": np.clip(rng.normal(green_mu, 0.18, n), 0, 1),  # std=0.18
            "crowd_density": np.clip(rng.normal(crowd_mu, 0.18, n), 0, 1),
            "pm25": rng.uniform(5, 40, n),  # pm25はほぼノイズとして機能
        }

    calm = make_class("穏やか", noise_mu=50, green_mu=0.45, crowd_mu=0.40, n=n_per_class)
    active = make_class("活発", noise_mu=62, green_mu=0.20, crowd_mu=0.60, n=n_per_class)

    dfs = []
    for d in [calm, active]:
        dfs.append(pd.DataFrame(d))
    return pd.concat(dfs, ignore_index=True)


# ===================================================================
# ラベル設計: 2クラス分類
# ===================================================================

# 「穏やか」クラス: 公園・住宅地
CALM_TYPES = {"公園", "住宅地"}
# 「活発」クラス: 駅前・商業施設
ACTIVE_TYPES = {"駅前", "商業施設"}

FEATURE_COLS = ["temperature", "noise_level", "green_ratio", "crowd_density", "pm25"]
FEATURE_LABELS = ["気温", "騒音レベル", "緑化率", "混雑度", "PM2.5"]
CLASS_NAMES = ["穏やか", "活発"]


def make_binary_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    place_type を2クラスに変換する。
    穏やか (0): 公園・住宅地
    活発  (1): 駅前・商業施設
    オフィス街は今回の分析から除外する。

    Parameters
    ----------
    df : pd.DataFrame
        入力データ（place_type 列を含む）

    Returns
    -------
    pd.DataFrame
        label 列 (0 or 1) を追加し、CALM/ACTIVE のみに絞ったデータフレーム
    """
    df = df.copy()
    unique_types = set(df["place_type"].unique())

    # サンプルデータは generate_sample_data() が「穏やか」「活発」の2値のみ生成する
    if unique_types <= {"穏やか", "活発"}:
        df["label"] = (df["place_type"] == "活発").astype(int)
        return df.dropna(subset=FEATURE_COLS + ["label"])

    # shared_data 由来のデータ（公園/駅前/商業施設/住宅地/オフィス街）の場合
    df["label"] = np.nan
    df.loc[df["place_type"].isin(CALM_TYPES), "label"] = 0
    df.loc[df["place_type"].isin(ACTIVE_TYPES), "label"] = 1
    # オフィス街は除外
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    return df.dropna(subset=FEATURE_COLS)


def prepare_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    データフレームから X, y を作成する。

    Parameters
    ----------
    df : pd.DataFrame
        label 列を含むデータフレーム

    Returns
    -------
    X : np.ndarray, shape (n, p)
    y : np.ndarray, shape (n,)  値は 0 or 1
    """
    X = df[FEATURE_COLS].values.astype(float)
    y = df["label"].values.astype(int)
    return X, y


# ===================================================================
# PLS-DA の学習と予測
# ===================================================================

class PLSDAClassifier:
    """
    PLSRegressionをラップしたPLS-DA分類器。

    PLS-DA の考え方:
        y をダミー変数（0 or 1）として PLSRegression で回帰する。
        予測値が 0.5 を超えれば「活発」クラス（1）と判定する。

    Attributes
    ----------
    n_components : int
        PLS成分数
    threshold : float
        分類の閾値（デフォルト 0.5）
    pls : PLSRegression
        内部の学習済みPLSモデル
    scaler : StandardScaler
        標準化器
    """

    def __init__(self, n_components: int = 3, threshold: float = 0.5) -> None:
        self.n_components = n_components
        self.threshold = threshold
        self.pls = PLSRegression(n_components=n_components, scale=False)
        self.scaler = StandardScaler()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSDAClassifier":
        """
        Parameters
        ----------
        X : np.ndarray, shape (n, p)
        y : np.ndarray, shape (n,)  0 or 1
        """
        X_scaled = self.scaler.fit_transform(X)
        # y は float に変換してダミー変数として回帰
        self.pls.fit(X_scaled, y.astype(float))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        クラス1（活発）の予測確率を返す。
        PLSの連続出力値をそのまま確率代わりに使う（0-1の範囲外になりうる）。

        Parameters
        ----------
        X : np.ndarray, shape (n, p)

        Returns
        -------
        np.ndarray, shape (n,)
        """
        X_scaled = self.scaler.transform(X)
        return self.pls.predict(X_scaled).ravel()

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        X : np.ndarray, shape (n, p)

        Returns
        -------
        np.ndarray, shape (n,)  0 or 1
        """
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """正解率を返す（cross_val_score 互換インターフェース）。"""
        return accuracy_score(y, self.predict(X))


# ===================================================================
# 交差検証: コンポーネント数 vs 精度（過学習の可視化）
# ===================================================================

def cv_by_n_components(
    X: np.ndarray,
    y: np.ndarray,
    max_components: int = 5,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[list[float], list[float]]:
    """
    コンポーネント数を 1〜max_components と変えながら、
    訓練精度と交差検証精度を計算する。

    Parameters
    ----------
    X : np.ndarray
        説明変数（生スケール）
    y : np.ndarray
        ラベル (0 or 1)
    max_components : int
        試すコンポーネント数の最大値
    n_splits : int
        交差検証の分割数
    seed : int
        乱数シード

    Returns
    -------
    train_scores : list[float]
        各成分数での訓練精度
    val_scores : list[float]
        各成分数での交差検証精度
    """
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_scores = []
    val_scores = []

    for k in range(1, max_components + 1):
        fold_train, fold_val = [], []
        for train_idx, val_idx in kf.split(X, y):
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y[train_idx], y[val_idx]

            clf = PLSDAClassifier(n_components=k)
            clf.fit(X_tr, y_tr)
            fold_train.append(clf.score(X_tr, y_tr))
            fold_val.append(clf.score(X_va, y_va))

        train_scores.append(np.mean(fold_train))
        val_scores.append(np.mean(fold_val))

    return train_scores, val_scores


# ===================================================================
# 可視化関数
# ===================================================================

def plot_cv_accuracy(
    train_scores: list[float],
    val_scores: list[float],
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    コンポーネント数 vs 訓練・検証精度の折れ線グラフを描画する。
    訓練精度と検証精度のギャップが過学習を示す。

    Parameters
    ----------
    train_scores : list[float]
        各コンポーネント数での訓練精度
    val_scores : list[float]
        各コンポーネント数での検証精度
    ax : plt.Axes or None

    Returns
    -------
    ax : plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    n_comp_range = range(1, len(train_scores) + 1)
    ax.plot(n_comp_range, train_scores, "o-", color="#E87722", label="訓練精度", linewidth=2)
    ax.plot(n_comp_range, val_scores, "s--", color="#5B9BD5", label="検証精度（5-fold CV）", linewidth=2)

    # 最良の検証精度に縦線
    best_k = int(np.argmax(val_scores)) + 1
    ax.axvline(best_k, color="gray", linestyle=":", linewidth=1, label=f"最良成分数 k={best_k}")

    ax.set_xlabel("コンポーネント数", fontsize=11)
    ax.set_ylabel("正解率", fontsize=11)
    ax.set_title("コンポーネント数 vs 精度（過学習の可視化）", fontsize=12)
    ax.set_xticks(list(n_comp_range))
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 過学習ゾーンを薄い赤で塗る（訓練 > 検証が大きい領域）
    gap = [t - v for t, v in zip(train_scores, val_scores)]
    gap_threshold = 0.05
    for i, (t, v, g) in enumerate(zip(train_scores, val_scores, gap)):
        if g > gap_threshold:
            ax.axvspan(i + 0.5, i + 1.5, alpha=0.1, color="red")

    return ax


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    混同行列を可視化する。

    Parameters
    ----------
    y_true : np.ndarray
        実ラベル
    y_pred : np.ndarray
        予測ラベル
    class_names : list[str]
        クラス名のリスト
    ax : plt.Axes or None

    Returns
    -------
    ax : plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("混同行列", fontsize=12)
    return ax


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """
    ROC曲線を描画する。

    Parameters
    ----------
    y_true : np.ndarray
        実ラベル (0 or 1)
    y_score : np.ndarray
        クラス1の予測スコア（連続値）
    ax : plt.Axes or None

    Returns
    -------
    ax : plt.Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    ax.plot(fpr, tpr, color="#E87722", linewidth=2, label=f"ROC曲線 (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="ランダム分類")
    ax.set_xlabel("偽陽性率 (FPR)", fontsize=11)
    ax.set_ylabel("真陽性率 (TPR)", fontsize=11)
    ax.set_title("ROC曲線", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    return ax


# ===================================================================
# メイン実行
# ===================================================================

def main() -> None:
    """演習スクリプトのメインルーティン。"""

    # --- データ準備
    raw_df = load_data()
    print(f"データ読み込み完了: {len(raw_df)} 行")

    df = make_binary_labels(raw_df)
    X, y = prepare_arrays(df)
    print(f"2クラス分類データ: 穏やか={int((y == 0).sum())}, 活発={int((y == 1).sum())}")

    # --- 交差検証でコンポーネント数を探索
    MAX_COMPONENTS = 5  # 特徴量数が5のため上限は5
    print(f"\nコンポーネント数 1〜{MAX_COMPONENTS} で交差検証中...")
    train_scores, val_scores = cv_by_n_components(X, y, max_components=MAX_COMPONENTS)

    best_k = int(np.argmax(val_scores)) + 1
    print(f"最良コンポーネント数: k={best_k} (検証精度={val_scores[best_k - 1]:.3f})")
    if max(val_scores) - min(val_scores) < 1e-9:
        print("  注意: 検証精度が全成分数で同じため、k は先頭（k=1）が選ばれています")

    # --- 最良のモデルで全データ学習 → 評価
    clf = PLSDAClassifier(n_components=best_k)
    clf.fit(X, y)
    y_pred = clf.predict(X)
    y_score = clf.predict_proba(X)

    acc = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_score)
    print(f"\n最終モデル評価（学習に使った全データ。交差検証ではない）: 正解率={acc:.3f}, AUC={auc:.3f}")
    print(f"混同行列:\n{confusion_matrix(y, y_pred)}")

    # --- 可視化（3つのプロット）
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("第10回 PLS-DAと交差検証", fontsize=14, fontweight="bold")

    plot_cv_accuracy(train_scores, val_scores, ax=axes[0])
    plot_confusion_matrix(y, y_pred, CLASS_NAMES, ax=axes[1])
    plot_roc_curve(y, y_score, ax=axes[2])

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

Q1. コンポーネント数 vs 精度のグラフを見て、「訓練精度は上がり続けるのに
    検証精度が頭打ちになる成分数」はいくつですか？
    これが過学習のサインである理由を説明してください。

Q2. オフィス街も含めた3クラス分類（穏やか / 活発 / オフィス街）に
    挑戦してください。One-vs-Rest で3つのモデルを作り、それぞれの AUC を比較してください。

Q3. 混同行列から「偽陽性（穏やかなのに活発と判定）」と「偽陰性（活発なのに穏やかと判定）」の
    件数を読み取り、精度 (Precision) と再現率 (Recall) を手計算してください。
    （ヒント: sklearn.metrics.classification_report を使って答え合わせ）

Q4. ROC曲線のAUC値が 0.5 の場合と 1.0 の場合、それぞれどのような
    モデルを意味するか説明してください。また今回の結果は「良好」と言えますか？

Q5. PLS-DAとロジスティック回帰はどちらも2クラス分類に使えます。
    特徴量が多く、かつ互いに相関している場合、どちらが有利ですか？
    理由とともに答えてください。
"""


# ===================================================================
# ヒント辞書
# ===================================================================

HINTS = {
    1: [
        # L1: 方向性
        "コンポーネント数 vs 精度のグラフで、訓練精度が上がり続けても"
        "検証精度が頭打ち・低下し始める成分数を目で確認してください。"
        "それが過学習のサインです。",
        # L2: 使うべきAPIや手順
        "cv_by_n_components() が返す train_scores と val_scores を\n"
        "np.argmax(val_scores) + 1 で最良コンポーネント数を特定します。\n"
        "plot_cv_accuracy() でグラフが描かれるので、赤い過学習ゾーンの位置を確認しましょう。",
        # L3: コードの断片
        "train_scores, val_scores = cv_by_n_components(X, y, max_components=5)\n"
        "best_k = int(np.argmax(val_scores)) + 1\n"
        "print(f'最良コンポーネント数: k={best_k}')\n"
        "print(f'訓練精度: {train_scores[best_k-1]:.3f}')\n"
        "print(f'検証精度: {val_scores[best_k-1]:.3f}')",
    ],
    2: [
        # L1: 方向性
        "オフィス街も含めた3クラス分類では One-vs-Rest 戦略を使います。"
        "各クラスを「そのクラスか否か」の2値問題として PLSDAClassifier を3つ作成してください。",
        # L2: 使うべきAPIや手順
        "place_type が ['穏やか', '活発', 'オフィス街'] の3値になるよう\n"
        "make_binary_labels() を参考にラベルを作成します。\n"
        "各クラスについて (y == k).astype(int) でダミー変数を作り、\n"
        "PLSDAClassifier で fit → predict_proba → roc_auc_score を計算します。",
        # L3: コードの断片
        "from sklearn.metrics import roc_auc_score\n"
        "class_labels = ['穏やか', '活発', 'オフィス街']\n"
        "for i, cls in enumerate(class_labels):\n"
        "    y_bin = (y_multi == i).astype(int)\n"
        "    clf = PLSDAClassifier(n_components=best_k)\n"
        "    clf.fit(X, y_bin)\n"
        "    score = clf.predict_proba(X)\n"
        "    auc = roc_auc_score(y_bin, score)\n"
        "    print(f'{cls}: AUC={auc:.3f}')",
    ],
    3: [
        # L1: 方向性
        "混同行列の各セルから偽陽性（FP）と偽陰性（FN）を読み取り、"
        "Precision = TP/(TP+FP)、Recall = TP/(TP+FN) を手計算してください。",
        # L2: 使うべきAPIや手順
        "confusion_matrix(y, y_pred) の返り値は [[TN, FP], [FN, TP]] の形です。\n"
        "cm[1, 1] が TP、cm[0, 1] が FP、cm[1, 0] が FN です。\n"
        "答え合わせには classification_report(y, y_pred, target_names=CLASS_NAMES) を使います。",
        # L3: コードの断片
        "from sklearn.metrics import classification_report\n"
        "cm = confusion_matrix(y, y_pred)\n"
        "TN, FP, FN, TP = cm.ravel()\n"
        "precision = TP / (TP + FP)\n"
        "recall    = TP / (TP + FN)\n"
        "print(f'Precision={precision:.3f}, Recall={recall:.3f}')\n"
        "print(classification_report(y, y_pred, target_names=CLASS_NAMES))",
    ],
    4: [
        # L1: 方向性
        "AUC=0.5 はランダム分類、AUC=1.0 は完全分類を意味します。"
        "今回の AUC 値を確認し、実用上「良好」な基準（AUC > 0.7 など）と比べてください。",
        # L2: 使うべきAPIや手順
        "roc_auc_score(y, y_score) で AUC を計算します。\n"
        "ROC曲線は roc_curve(y, y_score) → (fpr, tpr, thresholds) を返します。\n"
        "AUC = 0.5 は対角線と一致（ランダム）、AUC = 1.0 は左上の角を通る理想曲線です。",
        # L3: コードの断片
        "fpr, tpr, thresholds = roc_curve(y, y_score)\n"
        "auc = roc_auc_score(y, y_score)\n"
        "print(f'AUC = {auc:.3f}')\n"
        "# AUC > 0.8: 良好, > 0.7: 許容範囲, <= 0.5: ランダム以下",
    ],
    5: [
        # L1: 方向性
        "特徴量間に多重共線性がある場合、PLS-DAとロジスティック回帰の"
        "どちらが安定した係数推定を行えるかを考えてください。",
        # L2: 使うべきAPIや手順
        "ロジスティック回帰は特徴量が相関していると係数が不安定になります（多重共線性問題）。\n"
        "PLS-DAは相関を除いた潜在変数（スコア）に回帰するため、\n"
        "特徴量間の相関が高い場合でも安定します。\n"
        "np.corrcoef(X.T) で特徴量間の相関行列を確認してみましょう。",
        # L3: コードの断片
        "import pandas as pd\n"
        "corr_df = pd.DataFrame(X, columns=FEATURE_LABELS).corr()\n"
        "print(corr_df.round(2))\n"
        "# |相関| > 0.7 の特徴量ペアがあればPLS-DAが有利",
    ],
}


# ===================================================================
# 自動チェック
# ===================================================================

def build_checks():
    """PLS-DA・交差検証演習の自動チェックリストを返す。"""
    from pathlib import Path as _Path

    out_png = _Path(__file__).parent / "exercise_output.png"

    # データとモデルを再計算して検証用に取得
    try:
        _raw = load_data()
        _df = make_binary_labels(_raw)
        _X, _y = prepare_arrays(_df)
        _clf = PLSDAClassifier(n_components=3)
        _clf.fit(_X, _y)
        _y_pred = _clf.predict(_X)
        _y_score = _clf.predict_proba(_X)
        _acc = accuracy_score(_y, _y_pred)
        _auc = roc_auc_score(_y, _y_score)
        _data_ok = True
    except Exception:
        _y_pred = None
        _y_score = None
        _acc = 0.0
        _auc = 0.0
        _data_ok = False

    return [
        # チェック1: PNGが生成されているか
        (
            "exercise_output.png が生成されている",
            out_png.exists() and out_png.stat().st_size > 0,
            "`python exercise.py` を実行して図を生成してください",
        ),
        # チェック2: 2クラスのデータが正しく準備されているか
        (
            "ラベルが 0 と 1 の2クラスになっている",
            _data_ok and _y_pred is not None and set(np.unique(_y_pred)) <= {0, 1},
            "make_binary_labels() の出力を確認してください",
        ),
        # チェック3: 正解率がランダム以上か（>= 0.5）
        (
            "モデルの正解率がランダム分類（50%）を超えている",
            _data_ok and _acc >= 0.5,
            "PLSDAClassifier の fit() に正しい X, y を渡しているか確認してください",
        ),
        # チェック4: AUC がランダム以上か（>= 0.5）
        (
            "AUC が 0.5 以上である（ランダム分類より良い）",
            _data_ok and _auc >= 0.5,
            "predict_proba() の出力が 0/1 ラベルと対応しているか確認してください",
        ),
        # チェック5: 予測スコアが連続値（0/1 の二値ではない）
        (
            "predict_proba() の出力が連続値になっている（ROC曲線に必要）",
            _data_ok and _y_score is not None and len(np.unique(_y_score)) > 2,
            "predict_proba() ではなく predict() を使っていないか確認してください",
        ),
    ]


# ===================================================================
# エントリポイント
# ===================================================================

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第10回 演習: PLS-DAと交差検証による分類性能の評価")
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
