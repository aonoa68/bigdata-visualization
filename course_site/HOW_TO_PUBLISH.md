# サイトの公開手順

このリポジトリは、**科目ディレクトリ全体**を1つのリポジトリとして公開します。
`course_site/` がサイト、`講義資料/` が演習スクリプトと講義ノートの実体です。
各回のページから `講義資料/` の `exercise.py` へリンクしているため、
両方を同じリポジトリに入れる必要があります。

## 初回のみ（リポジトリ作成〜公開）

### 1. GitHub でリポジトリを作成

```bash
gh repo create aonoa68/bigdata-visualization --public
```

### 2. 科目ディレクトリで git を初期化して push

**`course_site/` ではなく、科目ディレクトリ**で実行してください。

```bash
git init
git add .
git commit -m "初回公開"
git branch -M main
git remote add origin https://github.com/aonoa68/bigdata-visualization.git
git push -u origin main
```

### 3. サイトを公開

`mkdocs.yml` が `course_site/` にあるので、設定ファイルの場所を指定します。

```bash
mkdocs gh-deploy -f course_site/mkdocs.yml --force
```

公開先は https://aonoa68.github.io/bigdata-visualization/ です。

## 2回目以降（更新するとき）

```bash
git add .
git commit -m "更新内容"
git push
mkdocs gh-deploy -f course_site/mkdocs.yml --force
```

`git push` はソースの保存、`gh-deploy` はサイトの公開です。両方必要です。

## 注意

- `__pycache__/` と `*.pyc` は `.gitignore` で除外しています。
- 他の授業サイト（統計学Ⅰ・統計学Ⅱ・社会調査入門・行動計量学）も
  同じ手動の `gh-deploy` 方式です。自動公開のワークフローは使っていません。
