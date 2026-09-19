# 受講前セットアップガイド
## ビッグデータ応用Ⅰ〔データの可視化〕

このガイドを **第1回授業の前日まで** に完了してください。  
順番通りに進めれば、プログラミング経験が少なくても完了できます。  
詰まった場合はLMSの質問板に投稿してください。

---

## 所要時間の目安

| 状況 | 時間 |
|---|---|
| Pythonを使ったことがある | 約20分 |
| Pythonを初めてインストールする | 約40〜60分 |

---

## LMS（学習管理システム）の使い方

この授業では LMS を以下の用途で使います。

| 用途 | 場所 |
|---|---|
| 授業資料のダウンロード | コースページ → 「第XX回」→ ファイル添付 |
| 演習の提出 | コースページ → 「第XX回 提出」→ ファイルアップロード |
| 質問の投稿 | コースページ → 「質問板」→ トピック作成 |
| フィードバックの受け取り | コースページ → 提出済みファイル → コメント欄 |

### LMS へのアクセス方法

> **【先生から別途案内があります】**  
> コースページのURL・ログイン方法・登録コードは初回授業またはメールで案内します。

### 質問板の使い方

詰まったときは以下の形式で投稿してください。担当者が確認して返信します。

```
【第X回 演習Y について】

■ 起きていること
（例）KeyError: 'happiness_score' というエラーが出ます

■ エラーメッセージ（全文）
Traceback (most recent call last):
  ...

■ 該当のコード（前後5行程度）
df["happiness_score"].mean()

■ 試したこと
python exercise.py --hint 2 を実行したが解決しなかった
```

> **ポイント**: `python exercise.py --hint N` と `python ../ask.py "質問"` を先に試してから投稿してください。自己解決できる場合が多いです。

### 演習の提出方法

各回の締切までに **exercise.py ファイルそのもの**を LMS にアップロードしてください。  
提出ファイル名: `学籍番号_ex第XX回.py`（例: `A12345_ex03.py`）

---

## ステップ1: Python のインストール確認

ターミナル（macOS）またはコマンドプロンプト（Windows）を開いて以下を実行してください。

```
python --version
```

**`Python 3.10.x` 〜 `Python 3.12.x` と表示された場合 → ステップ2へ進む**

表示されない、または `Python 2.x` と表示された場合は以下からインストールします。

### Python のインストール（必要な場合のみ）

1. [https://www.python.org/downloads/](https://www.python.org/downloads/) を開く
2. 「Download Python 3.12.x」ボタンをクリック
3. ダウンロードしたインストーラーを実行
4. **Windows の場合**: 「Add Python to PATH」にチェックを入れてからインストール
5. インストール後、ターミナルを再起動して `python --version` を再実行

---

## ステップ2: ライブラリの一括インストール

ターミナルで以下を **1行ずつ** 実行してください（数分かかります）。

```
pip install numpy pandas matplotlib seaborn scipy
pip install scikit-learn
pip install duckdb polars pyarrow
pip install plotly dash
```

### エラーが出た場合

`pip` が見つからないと言われた場合:
```
python -m pip install numpy pandas matplotlib seaborn scipy
python -m pip install scikit-learn
python -m pip install duckdb polars pyarrow
python -m pip install plotly dash
```

---

## ステップ3: 日本語フォントの設定

グラフに日本語を表示するために必要です。お使いのOSに合わせて設定してください。

### macOS の場合

追加作業は不要です。「Hiragino Sans」が標準で入っています。

### Windows の場合

「Meiryo」フォントが標準で入っているため、追加作業は不要です。  
ただし、グラフを実行したときに文字化けした場合は以下をコードの先頭に追加してください。

```python
import matplotlib
matplotlib.rcParams["font.family"] = "Meiryo"
```

### Linux の場合

```
sudo apt-get install fonts-ipafont
```

インストール後、コードの先頭に以下を追加してください。

```python
import matplotlib
matplotlib.rcParams["font.family"] = "IPAGothic"
```

---

## ステップ4: 授業ファイルのダウンロードと配置

LMSから「講義資料.zip」をダウンロードして解凍してください。  
解凍後のフォルダ構成が以下のようになっていることを確認してください。

```
講義資料/
  README.md
  shared_data.py       ← 共通データ生成スクリプト
  layer1_helper.py     ← ヒント・チェック機能
  ask.py               ← AIチャットボット（任意）
  第01回_可視化の基本原則/
    exercise.py
    lecture.md
  第02回_グラフ種類の選択/
  ...（第14回まで）
```

---

## ステップ5: 動作確認（必須）

### 5-1. データの生成

ターミナルで `講義資料/` フォルダに移動してから実行してください。

```
cd 講義資料
python shared_data.py
```

以下のような出力が表示されれば成功です。

```
行数: 1200, 列数: 14
期間: 2024-04-02 〜 2024-09-23
地点数: 50
場所種別: {'公園': ..., '駅前': ..., ...}
data/city_emotion.parquet に保存しました。
```

### 5-2. 第1回演習の動作確認

```
cd 第01回_可視化の基本原則
python exercise.py
```

グラフが表示されるか、PNGファイルが生成されれば成功です。

### 5-3. ヒント機能の動作確認

```
python exercise.py --hint 1
```

以下のような出力が出れば層1（AI子守り）の設定は完了です。

```
════════════════════════════════════════════════════════════════
  演習1 ヒント（レベル 1/3）

  🔹 [方向性]
      ...
════════════════════════════════════════════════════════════════
```

---

## よくあるトラブルと対処

### `ModuleNotFoundError: No module named 'duckdb'`

```
pip install duckdb
```

### グラフに文字が表示されない（□□□□と表示される）

お使いのOSに合ったフォント設定（ステップ3）を確認してください。

### `python` コマンドが見つからない（Windows）

`python` の代わりに `py` または `python3` を試してください。

```
py --version
py exercise.py
```

### `pip install` が遅い・止まる

大学のWi-Fiで問題が起きることがあります。自宅のネットワークで試してください。

### それでも解決しない場合

LMSの質問板に以下を貼り付けて投稿してください。

1. 実行したコマンド
2. 表示されたエラーメッセージ（全文）
3. OS（macOS / Windows / Linux）とバージョン
4. Python のバージョン（`python --version` の結果）

---

## セットアップ完了チェックリスト

提出前に全項目を確認してください。

- [ ] `python --version` で 3.10〜3.12 が表示される
- [ ] `python shared_data.py` が正常に完了し `data/` フォルダが生成された
- [ ] `python exercise.py` でグラフが表示またはPNGが生成された
- [ ] `python exercise.py --hint 1` でヒントが表示された

全項目チェックできたら、第1回授業の準備完了です。
