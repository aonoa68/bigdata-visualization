# ビッグデータ応用Ⅰ〔データの可視化〕 講義資料

担当: 小野原彩香 / 対象: 3年前期

## セットアップ

```bash
pip install numpy pandas matplotlib seaborn scikit-learn plotly dash duckdb polars pyarrow scipy
```

## 初回データ生成

```bash
cd 講義資料/
python shared_data.py   # data/city_emotion.parquet を生成
```

生成されるデータ: 50地点 × 24週（2024年4〜9月）= 1200行。
属性: `location_id, place_type, latitude, longitude, week, temperature, noise_level, green_ratio, crowd_density, pm25, happiness_score, stress_score, sentiment_score, visit_count`

---

## 授業計画と資料一覧

| 回 | テーマ | ライブラリ |
|---|---|---|
| [第1回](第01回_可視化の基本原則/) | 可視化の基本原則・誤読を生まないグラフ | matplotlib |
| [第2回](第02回_グラフ種類の選択/) | データ関係性に応じたグラフ種類の選択 | matplotlib, seaborn |
| [第3回](第03回_DuckDBによるデータ集計/) | DuckDB（SQL）による大規模データ集計 | duckdb |
| [第4回](第04回_Polarsによるデータ前処理/) | Polars遅延評価によるメモリ効率の良い前処理 | polars |
| [第5回](第05回_PCAによる次元削減と可視化/) | PCAによる多次元地点データの次元削減・可視化 | sklearn |
| [第6回](第06回_PCAバイプロット/) | PCAバイプロットによる主成分と変数の関係可視化 | sklearn, seaborn |
| [第7回](第07回_k-meansクラスタリング/) | k-meansクラスタリングと色分け可視化 | sklearn |
| [第8回](第08回_クラスタリングの安定性評価/) | シルエット分析・ブートストラップによる安定性評価 | sklearn |
| [第9回](第09回_PLS回帰とVIPスコア/) | PLS回帰のVIPスコアによる重要特徴量特定 | sklearn |
| [第10回](第10回_PLS-DAと交差検証/) | PLS-DAと交差検証による分類性能評価 | sklearn |
| [第11回](第11回_インタラクティブ時系列チャート/) | Plotlyによるインタラクティブ時系列チャート | plotly |
| [第12回](第12回_ダッシュボード設計/) | Dashによるダッシュボード設計 | dash |
| [第13回](第13回_可視化の品質レビュー/) | 可読性・アクセシビリティのレビューと改善 | matplotlib |
| [第14回](第14回_データストーリーテリング/) | データストーリーテリングと洞察の伝達 | matplotlib |

---

## 各回のファイル構成

```
第NN回_テーマ名/
  exercise.py   # ハンズオン演習スクリプト（演習問題5問含む）
  lecture.md    # 講義ノート（概念解説・コード説明・課題）
```

## 成績評価

- 週間演習: 30%（各回の exercise.py 提出）
- 期末ダッシュボード: 50%（第12〜14回で設計・実装・発表）
- レビュー参加: 20%（第13回ピアレビュー）
