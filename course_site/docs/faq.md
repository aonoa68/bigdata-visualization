# Q&A

## 質問の投稿方法

!!! info "投稿前に確認してください"
    1. `python exercise.py --hint N` を試した
    2. `python ../../ask.py "質問内容"` を試した
    3. このページの既存Q&Aを検索した

    それでも解決しない場合は以下の形式で GitHub の Issues に投稿してください。

**投稿先**: [GitHub Issues](https://github.com/aonoa68/bigdata-visualization/issues/new)

```
タイトル: 【第X回 演習Y】エラーの概要

本文:
■ 起きていること

■ エラーメッセージ（全文）

■ 該当コード（前後5行）

■ 試したこと（--hint, ask.py など）

■ OS / Python バージョン
```

---

## よくある質問

### 環境・セットアップ

??? question "`ModuleNotFoundError` が出る"
    不足しているライブラリをインストールしてください。
    ```
    pip install <ライブラリ名>
    ```
    例: `ModuleNotFoundError: No module named 'duckdb'` → `pip install duckdb`

??? question "グラフに文字が表示されない（□□□□）"
    日本語フォントの設定が必要です。[セットアップガイド](setup.md) の「ステップ3」を確認してください。

??? question "`python` コマンドが見つからない（Windows）"
    `python` の代わりに `py` または `python3` を試してください。

### 演習

??? question "演習問題の意味がわからない"
    まず `--hint 1` で方向性を確認してください。
    ```
    python exercise.py --hint N
    ```

??? question "`--check` で ❌ が出る"
    ❌ の下に表示される「→ アドバイス」を読んで修正してください。修正後に再度 `--check` を実行してください。

??? question "グラフが表示されない（PNG は生成される）"
    `plt.show()` が不要な環境では PNG 保存のみになります。`plt.savefig()` でファイルが生成されていれば問題ありません。

### 提出

??? question "提出ファイル名のルールは？"
    `学籍番号_ex第XX回.py`（例: `A12345_ex03.py`）

??? question "締切を過ぎてしまった"
    1週間以内であれば減点なしで受け付けます。それ以降は個別に相談してください。

### ピアレビュー

??? question "担当者が割り当てられていない"
    提出が確認できていない可能性があります。まず自分の提出を確認してから、[Issues](https://github.com/aonoa68/bigdata-visualization/issues/new) で連絡してください。

### 期末ダッシュボード

??? question "使うデータは授業のデータだけですか？"
    授業で使った `city_emotion` データを使ってください。外部データの追加は加点対象になりますが、必須ではありません。

??? question "Dash 以外の方法（Streamlit など）でもいいですか？"
    第12回で学んだ Dash を使ってください。Streamlit は授業で扱っていないため評価できません。
