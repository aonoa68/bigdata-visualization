"""
grade.py  —  AI子守り 層3: 提出物の自動採点・フィードバック

使い方:
    # 1ファイルを採点
    python grade.py submissions/学籍番号_exercise.py --session 3

    # フォルダ内の全ファイルを一括採点
    python grade.py submissions/*.py --session 3

    # 採点結果を CSV にまとめる（先生の確認用）
    python grade.py submissions/*.py --session 3 --csv results.csv

    # 要確認フラグが立ったファイルだけ詳細を見る
    python grade.py submissions/*.py --session 3 --flag-only

事前準備:
    pip install anthropic
    export ANTHROPIC_API_KEY="sk-ant-..."

先生の確認フロー:
    1. python grade.py submissions/*.py --session 3 --csv results.csv を実行
    2. results.csv を開いて「要確認」列でフィルタリング
    3. 🔴 フラグのファイルだけ手動でレビュー
    4. 残りは自動フィードバックをそのまま LMS で返す
"""

import sys
import os
import re
import csv
import json
import argparse
import textwrap
from pathlib import Path
from datetime import datetime


# ──────────────────────────────────────────────
# 回別の採点基準
# ──────────────────────────────────────────────

SESSION_RUBRICS = {
    1: {
        "title": "可視化の基本原則",
        "required_imports": ["matplotlib"],
        "required_outputs": [".png"],
        "key_concepts": ["チャートジャンク", "データ-インク比", "Lie Factor", "ylim", "spines"],
        "exercise_keywords": [
            "ylim(0", "set_ylim",        # 演習1: Y軸修正
            "colorblind", "Okabe",       # 演習2: パレット
            "spines",                    # 演習3: 枠線除去
            "Lie Factor", "lie_factor",  # 演習4
            "yaxis.grid",                # 演習5
        ],
    },
    2: {
        "title": "グラフ種類の選択",
        "required_imports": ["matplotlib", "seaborn"],
        "required_outputs": [".png"],
        "key_concepts": ["棒グラフ", "折れ線", "散布図", "ヒストグラム", "箱ひげ図", "ヒートマップ"],
        "exercise_keywords": ["bar(", "plot(", "scatter(", "hist(", "boxplot(", "heatmap("],
    },
    3: {
        "title": "DuckDBによるデータ集計",
        "required_imports": ["duckdb"],
        "required_outputs": [".png"],
        "key_concepts": ["GROUP BY", "WINDOW", "CASE WHEN", "read_parquet"],
        "exercise_keywords": ["GROUP BY", "PARTITION BY", "CASE WHEN", "AVG(", "COUNT("],
    },
    4: {
        "title": "Polarsによるデータ前処理",
        "required_imports": ["polars"],
        "required_outputs": [".png"],
        "key_concepts": ["LazyFrame", "lazy()", "collect()", "filter", "groupby"],
        "exercise_keywords": ["lazy()", "collect()", ".filter(", ".group_by(", "scan_parquet"],
    },
    5: {
        "title": "PCAによる次元削減と可視化",
        "required_imports": ["sklearn", "PCA"],
        "required_outputs": [".png"],
        "key_concepts": ["PCA", "StandardScaler", "explained_variance_ratio_", "components_"],
        "exercise_keywords": ["PCA(", "StandardScaler", "fit_transform", "explained_variance"],
    },
    6: {
        "title": "PCAバイプロット",
        "required_imports": ["sklearn", "PCA"],
        "required_outputs": [".png"],
        "key_concepts": ["biplot", "loadings", "components_", "annotate", "arrow"],
        "exercise_keywords": ["components_", "annotate(", "arrowprops", "FancyArrow", "heatmap"],
    },
    7: {
        "title": "k-meansクラスタリング",
        "required_imports": ["sklearn", "KMeans"],
        "required_outputs": [".png"],
        "key_concepts": ["KMeans", "inertia_", "エルボー法", "cluster_centers_", "fit_predict"],
        "exercise_keywords": ["KMeans(", "inertia_", "fit_predict", "cluster_centers_"],
    },
    8: {
        "title": "クラスタリングの安定性評価",
        "required_imports": ["sklearn", "silhouette"],
        "required_outputs": [".png"],
        "key_concepts": ["silhouette_score", "silhouette_samples", "Jaccard", "ブートストラップ"],
        "exercise_keywords": ["silhouette_samples", "silhouette_score", "jaccard", "bootstrap"],
    },
    9: {
        "title": "PLS回帰とVIPスコア",
        "required_imports": ["sklearn", "PLSRegression"],
        "required_outputs": [".png"],
        "key_concepts": ["PLSRegression", "VIP", "x_weights_", "x_scores_"],
        "exercise_keywords": ["PLSRegression(", "x_weights_", "VIP", "vip"],
    },
    10: {
        "title": "PLS-DAと交差検証",
        "required_imports": ["sklearn", "cross_val"],
        "required_outputs": [".png"],
        "key_concepts": ["PLS-DA", "cross_val_score", "confusion_matrix", "roc_curve", "AUC"],
        "exercise_keywords": ["cross_val_score", "confusion_matrix", "roc_curve", "ConfusionMatrix"],
    },
    11: {
        "title": "インタラクティブ時系列チャート",
        "required_imports": ["plotly"],
        "required_outputs": [".html"],
        "key_concepts": ["plotly", "rangeselector", "update_layout", "write_html"],
        "exercise_keywords": ["write_html", "rangeselector", "update_layout", "add_trace"],
    },
    12: {
        "title": "ダッシュボード設計",
        "required_imports": ["dash"],
        "required_outputs": [],
        "key_concepts": ["Dash", "callback", "Input", "Output", "dcc.Dropdown"],
        "exercise_keywords": ["@app.callback", "Input(", "Output(", "dcc.Dropdown"],
    },
    13: {
        "title": "可視化の品質レビュー",
        "required_imports": ["matplotlib", "seaborn"],
        "required_outputs": ["fig_quality_before_after.png", "fig_accessibility.png"],
        "key_concepts": ["colorblind", "annotate", "データ-インク比", "spines"],
        "exercise_keywords": ["colorblind", "annotate(", "spines", "data_ink"],
    },
    14: {
        "title": "データストーリーテリング",
        "required_imports": ["matplotlib"],
        "required_outputs": ["report.png"],
        "key_concepts": ["GridSpec", "起承転結", "annotate", "savefig"],
        "exercise_keywords": ["GridSpec(", "annotate(", "savefig(", "linregress"],
    },
}


# ──────────────────────────────────────────────
# 静的チェック（API不要）
# ──────────────────────────────────────────────

def static_checks(code, session_num):
    rubric = SESSION_RUBRICS.get(session_num, {})
    results = []

    # 必須ライブラリのインポート確認
    for lib in rubric.get("required_imports", []):
        ok = lib in code
        results.append({
            "item": f"`{lib}` をインポートしている",
            "ok": ok,
            "advice": f"`import {lib}` または `from {lib} import ...` を追加してください",
            "flag": not ok,
        })

    # 出力ファイルの生成コード確認
    for ext in rubric.get("required_outputs", []):
        if ext.startswith("."):
            ok = ext in code
            results.append({
                "item": f"{ext} ファイルを保存するコードがある",
                "ok": ok,
                "advice": f"savefig(...) や write_html(...) で {ext} を出力してください",
                "flag": not ok,
            })
        else:
            ok = ext in code
            results.append({
                "item": f"`{ext}` を出力するコードがある",
                "ok": ok,
                "advice": f"ファイル名 `{ext}` を出力するコードを追加してください",
                "flag": not ok,
            })

    # 演習キーワードの出現確認（何割取り組んでいるか）
    keywords = rubric.get("exercise_keywords", [])
    if keywords:
        found = sum(1 for kw in keywords if kw.lower() in code.lower())
        ratio = found / len(keywords)
        ok = ratio >= 0.3  # 30%以上のキーワードが含まれていれば最低限OK
        results.append({
            "item": f"演習キーワードの網羅率 ({found}/{len(keywords)} = {ratio:.0%})",
            "ok": ok,
            "advice": "演習で扱うキーワード（API名・概念）がコードに含まれていません。未完成の演習があるかもしれません",
            "flag": ratio < 0.2,  # 20%未満は要確認フラグ
        })

    # 日本語文字列の存在確認（ラベル・タイトル）
    has_jp = bool(re.search(r'[^\x00-\x7F]', code))
    results.append({
        "item": "日本語のラベル・タイトル・コメントがある",
        "ok": has_jp,
        "advice": "グラフのタイトルや軸ラベルを日本語にしてください",
        "flag": not has_jp,
    })

    # 演習問題への取り組み確認（穴埋めが残っていないか）
    blanks = code.count("___") + code.count("# TODO") + code.count("pass  #")
    ok = blanks == 0
    results.append({
        "item": f"未完成の穴埋め（___/TODO）がない（{blanks}箇所）",
        "ok": ok,
        "advice": f"{blanks} 箇所の穴埋めや TODO が残っています。すべて埋めてから提出してください",
        "flag": blanks > 2,
    })

    return results


# ──────────────────────────────────────────────
# AI評価（Claude API）
# ──────────────────────────────────────────────

AI_EVAL_PROMPT = """
あなたは大学のデータ可視化演習の採点者です。
以下の学生コードを採点してください。

## 採点観点（各20点、合計100点）

1. **概念の理解** (20点): {key_concepts} などの授業の核心的な概念がコードに現れているか
2. **演習の完成度** (20点): 演習問題に実際に取り組んでいるか（穴埋め・コメント記述の有無）
3. **コードの品質** (20点): 適切な変数名・コメント・構造になっているか
4. **可視化の適切さ** (20点): グラフ種類・ラベル・配色の選択が適切か
5. **独自の工夫** (20点): 指示以上の改善や試行錯誤の跡が見られるか

## 出力形式（必ずこの形式で返すこと）

SCORE_概念理解: XX
SCORE_演習完成度: XX
SCORE_コード品質: XX
SCORE_可視化適切さ: XX
SCORE_独自工夫: XX
TOTAL: XX

FEEDBACK_概念理解: （30字以内の日本語フィードバック）
FEEDBACK_演習完成度: （30字以内の日本語フィードバック）
FEEDBACK_コード品質: （30字以内の日本語フィードバック）
FEEDBACK_可視化適切さ: （30字以内の日本語フィードバック）
FEEDBACK_独自工夫: （30字以内の日本語フィードバック）

FLAG_要確認: YES または NO
FLAG_理由: （要確認の場合のみ、その理由を30字以内で）

STUDENT_FEEDBACK: （学生へのフィードバック全体。改善点と良かった点を含む。150字以内）
"""

def ai_evaluate(code, session_num, model, client):
    rubric = SESSION_RUBRICS.get(session_num, {})
    key_concepts = "、".join(rubric.get("key_concepts", []))

    # コードが長すぎる場合は先頭3000文字
    code_excerpt = code[:3000] + ("\n...(省略)..." if len(code) > 3000 else "")

    prompt = AI_EVAL_PROMPT.format(key_concepts=key_concepts)
    user_content = f"## 第{session_num}回（{rubric.get('title', '')}）の学生コード\n\n```python\n{code_excerpt}\n```"

    message = client.messages.create(
        model=model,
        max_tokens=500,
        system=prompt,
        messages=[{"role": "user", "content": user_content}],
    )
    return message.content[0].text


def parse_ai_response(text):
    result = {
        "scores": {},
        "feedbacks": {},
        "total": 0,
        "flag": False,
        "flag_reason": "",
        "student_feedback": "",
    }

    for line in text.splitlines():
        line = line.strip()
        if m := re.match(r"SCORE_(.+):\s*(\d+)", line):
            result["scores"][m.group(1)] = int(m.group(2))
        elif m := re.match(r"TOTAL:\s*(\d+)", line):
            result["total"] = int(m.group(1))
        elif m := re.match(r"FEEDBACK_(.+):\s*(.+)", line):
            result["feedbacks"][m.group(1)] = m.group(2).strip()
        elif m := re.match(r"FLAG_要確認:\s*(YES|NO)", line):
            result["flag"] = m.group(1) == "YES"
        elif m := re.match(r"FLAG_理由:\s*(.+)", line):
            result["flag_reason"] = m.group(1).strip()
        elif m := re.match(r"STUDENT_FEEDBACK:\s*(.+)", line):
            result["student_feedback"] = m.group(1).strip()

    return result


# ──────────────────────────────────────────────
# レポート生成
# ──────────────────────────────────────────────

def format_report(filename, static, ai_result, session_num):
    rubric = SESSION_RUBRICS.get(session_num, {})
    lines = []
    lines.append(f"\n{'═'*66}")
    lines.append(f"  📄 {filename}  （第{session_num}回: {rubric.get('title', '')}）")
    lines.append(f"{'─'*66}")

    # 静的チェック
    lines.append("  【静的チェック】")
    for r in static:
        icon = "✅" if r["ok"] else ("🔴" if r["flag"] else "❌")
        lines.append(f"  {icon}  {r['item']}")
        if not r["ok"]:
            lines.append(f"        → {r['advice']}")

    # AI評価
    if ai_result:
        lines.append("")
        lines.append("  【AI評価】")
        for key, score in ai_result["scores"].items():
            bar = "█" * (score // 4) + "░" * (5 - score // 4)
            fb = ai_result["feedbacks"].get(key, "")
            lines.append(f"  　{key:12s} {score:3d}点  {bar}  {fb}")
        lines.append(f"  　{'合計':12s} {ai_result['total']:3d}点")

        if ai_result["flag"]:
            lines.append(f"")
            lines.append(f"  🔴 要確認: {ai_result['flag_reason']}")

        lines.append("")
        lines.append("  【学生へのフィードバック（LMSに貼り付け用）】")
        for ln in textwrap.wrap(ai_result["student_feedback"], width=58):
            lines.append(f"  {ln}")

    lines.append(f"{'═'*66}")
    return "\n".join(lines)


# ──────────────────────────────────────────────
# CSV出力
# ──────────────────────────────────────────────

def write_csv(rows, output_path):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n📊 一覧CSV保存: {output_path}")


# ──────────────────────────────────────────────
# メイン
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AI子守り 層3: 提出物の自動採点",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            使い方の例:
              python grade.py submissions/12345_ex03.py --session 3
              python grade.py submissions/*.py --session 3 --csv results.csv
              python grade.py submissions/*.py --session 3 --flag-only
        """),
    )
    parser.add_argument("files", nargs="+", help="採点するファイル（複数可、glob可）")
    parser.add_argument("--session", "-s", type=int, required=True, metavar="N",
                        help="何回目の演習か（1〜14）")
    parser.add_argument("--csv", metavar="FILE", help="結果をCSVで保存するパス")
    parser.add_argument("--flag-only", action="store_true",
                        help="要確認フラグが立ったファイルだけ詳細を表示")
    parser.add_argument("--no-ai", action="store_true",
                        help="AI評価をスキップ（静的チェックのみ、APIキー不要）")
    parser.add_argument("--model", default="claude-haiku-4-5-20251001",
                        help="使用モデル（デフォルト: claude-haiku-4-5-20251001）")
    args = parser.parse_args()

    # APIクライアント初期化
    client = None
    if not args.no_ai:
        try:
            import anthropic
        except ImportError:
            print("❌ anthropic が未インストールです。pip install anthropic を実行してください。")
            print("   APIなしで実行するには --no-ai を付けてください。")
            sys.exit(1)

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            print("❌ ANTHROPIC_API_KEY が設定されていません。")
            print("   APIなしで実行するには --no-ai を付けてください。")
            sys.exit(1)

        client = anthropic.Anthropic(api_key=api_key)

    # ファイル収集
    files = [Path(f) for f in args.files if Path(f).exists() and Path(f).suffix == ".py"]
    if not files:
        print("❌ 採点対象の .py ファイルが見つかりません。")
        sys.exit(1)

    print(f"\n📋 採点開始: 第{args.session}回「{SESSION_RUBRICS.get(args.session, {}).get('title', '')}」")
    print(f"   対象ファイル数: {len(files)}")
    if args.no_ai:
        print("   モード: 静的チェックのみ")
    else:
        print(f"   モード: 静的チェック + AI評価（{args.model}）")

    csv_rows = []
    flag_count = 0

    for fpath in files:
        code = fpath.read_text(encoding="utf-8", errors="replace")

        # 静的チェック
        static = static_checks(code, args.session)
        static_flags = [r for r in static if r["flag"]]

        # AI評価
        ai_result = None
        if client:
            try:
                raw = ai_evaluate(code, args.session, args.model, client)
                ai_result = parse_ai_response(raw)
            except Exception as e:
                print(f"  ⚠️  {fpath.name}: AI評価エラー ({e})")

        # 要確認判定
        needs_review = bool(static_flags) or (ai_result and ai_result["flag"])
        if needs_review:
            flag_count += 1

        # 表示
        if not args.flag_only or needs_review:
            report = format_report(fpath.name, static, ai_result, args.session)
            print(report)

        # CSV用データ収集
        row = {
            "ファイル名": fpath.name,
            "要確認": "🔴" if needs_review else "",
            "静的チェック_NG数": len(static_flags),
            "AI合計点": ai_result["total"] if ai_result else "",
            "概念理解": ai_result["scores"].get("概念理解", "") if ai_result else "",
            "演習完成度": ai_result["scores"].get("演習完成度", "") if ai_result else "",
            "コード品質": ai_result["scores"].get("コード品質", "") if ai_result else "",
            "可視化適切さ": ai_result["scores"].get("可視化適切さ", "") if ai_result else "",
            "独自工夫": ai_result["scores"].get("独自工夫", "") if ai_result else "",
            "AI要確認理由": ai_result["flag_reason"] if ai_result else "",
            "学生フィードバック": ai_result["student_feedback"] if ai_result else "",
            "採点日時": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        csv_rows.append(row)

    # サマリー
    print(f"\n{'─'*66}")
    print(f"  採点完了: {len(files)} ファイル中 🔴 要確認 {flag_count} 件")
    if flag_count > 0:
        print(f"  要確認ファイルだけ見るには --flag-only を付けて再実行してください")
    print(f"{'─'*66}\n")

    # CSV出力
    if args.csv:
        write_csv(csv_rows, args.csv)


if __name__ == "__main__":
    main()
