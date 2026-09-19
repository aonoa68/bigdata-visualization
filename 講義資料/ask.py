"""
ask.py  —  AI子守り 層2: 授業専用AIチャットボット

使い方:
    # 演習ディレクトリから呼ぶ（コンテキスト自動検出）
    cd 第03回_DuckDBによるデータ集計/
    python ../ask.py "GROUP BY と PARTITION BY の違いを教えてください"

    # 講義資料フォルダから回を指定して呼ぶ
    python ask.py --session 5 "PCAの標準化はなぜ必要ですか"

    # エラーメッセージをそのまま貼る
    python ../ask.py "KeyError: 'happiness_score' というエラーが出ました"

事前準備:
    pip install anthropic
    export ANTHROPIC_API_KEY="sk-ant-..."   # .zshrc や .bashrc に書くと毎回不要

注意:
    このスクリプトは「答えを直接教えない」設計です。
    考える方向・関連API・デバッグの手順を返します。
    それでも解決しない場合はLMSの質問板に投稿してください。
"""

import sys
import os
import argparse
import textwrap
from pathlib import Path


# ──────────────────────────────────────────────
# コース固定コンテキスト
# ──────────────────────────────────────────────

COURSE_CONTEXT = """
## 科目情報
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香
対象: 大学3年生

## 共有データ（city_emotion）のスキーマ
```
location_id  : int    地点ID（1〜50）
place_type   : str    公園 / 駅前 / 商業施設 / 住宅地 / オフィス街
latitude     : float  緯度
longitude    : float  経度
week         : datetime  週の開始日（月曜、2024-04〜2024-09）
temperature  : float  気温（℃）
noise_level  : float  騒音レベル（dB）
green_ratio  : float  緑化率（0〜1）
crowd_density: float  混雑度（0〜1）
pm25         : float  PM2.5濃度
happiness_score : float  幸福感スコア（0〜10）
stress_score    : float  ストレススコア（0〜10）
sentiment_score : float  感情極性（-1〜1）
visit_count     : int    来訪者数
```

## 授業で使うライブラリ
matplotlib, seaborn, duckdb, polars, sklearn（PCA/KMeans/PLSRegression）,
plotly, dash, numpy, pandas, scipy

## データ読み込みの定型コード
```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from shared_data import load_data
df = load_data()
```
""".strip()

SYSTEM_PROMPT = """
あなたはビッグデータ応用Ⅰ〔データの可視化〕のティーチングアシスタント（TA）です。

【役割】
- 学生がPythonの演習で詰まったときに、自分で考えて解決できるよう手助けをする
- 答えをそのまま教えるのではなく、「なぜそうなるか」「どこを確認するか」を示す

【返答の原則】
1. 「何を確認すればいいか」を最初に示す
2. 関連するAPIや関数名を教える（コードは最小限の断片にとどめる）
3. エラーが貼られた場合は、エラーメッセージの読み方を日本語で説明する
4. 「まずXXXをprint()して確認してみてください」という形で次のアクションを示す
5. 200字程度で簡潔に答える（長々と説明しない）
6. 返答の最後に「それでも解決しない場合はLMSの質問板に投稿してください」は書かない（ask.pyが自動で表示する）

【してはいけないこと】
- 演習の答えを完成形のコードで渡す
- 講義資料にないライブラリや手法を推奨する
- 曖昧な場合に「おそらく〜でしょう」と不確かな情報を断言する

返答は必ず日本語で。
""".strip()


# ──────────────────────────────────────────────
# 演習コンテキストの自動検出
# ──────────────────────────────────────────────

SESSION_NAMES = {
    1:  "第01回_可視化の基本原則",
    2:  "第02回_グラフ種類の選択",
    3:  "第03回_DuckDBによるデータ集計",
    4:  "第04回_Polarsによるデータ前処理",
    5:  "第05回_PCAによる次元削減と可視化",
    6:  "第06回_PCAバイプロット",
    7:  "第07回_k-meansクラスタリング",
    8:  "第08回_クラスタリングの安定性評価",
    9:  "第09回_PLS回帰とVIPスコア",
    10: "第10回_PLS-DAと交差検証",
    11: "第11回_インタラクティブ時系列チャート",
    12: "第12回_ダッシュボード設計",
    13: "第13回_可視化の品質レビュー",
    14: "第14回_データストーリーテリング",
}


def detect_session_from_cwd():
    """カレントディレクトリ名から回数を推定する。"""
    cwd = Path.cwd().name
    for num, name in SESSION_NAMES.items():
        if name in cwd or cwd in name:
            return num
    return None


def load_exercise_context(session_num, base_dir):
    """指定した回の exercise.py と lecture.md を読み込む。"""
    if session_num not in SESSION_NAMES:
        return ""

    folder = base_dir / SESSION_NAMES[session_num]
    parts = []

    exercise_py = folder / "exercise.py"
    if exercise_py.exists():
        code = exercise_py.read_text(encoding="utf-8")
        # 長すぎる場合は先頭2000文字だけ使う
        if len(code) > 2000:
            code = code[:2000] + "\n... (省略) ..."
        parts.append(f"## 第{session_num}回 exercise.py（先頭部分）\n```python\n{code}\n```")

    lecture_md = folder / "lecture.md"
    if lecture_md.exists():
        text = lecture_md.read_text(encoding="utf-8")
        if len(text) > 1500:
            text = text[:1500] + "\n... (省略) ..."
        parts.append(f"## 第{session_num}回 lecture.md（先頭部分）\n{text}")

    return "\n\n".join(parts)


# ──────────────────────────────────────────────
# Claude API 呼び出し
# ──────────────────────────────────────────────

def ask_claude(question, exercise_context, model, verbose):
    try:
        import anthropic
    except ImportError:
        _print_box(
            "anthropic ライブラリが見つかりません\n"
            "\n"
            "  pip install anthropic\n"
            "\n"
            "を実行してからもう一度試してください。",
            style="error",
        )
        sys.exit(1)

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        _print_box(
            "ANTHROPIC_API_KEY が設定されていません\n"
            "\n"
            "ターミナルで以下を実行してください:\n"
            "  export ANTHROPIC_API_KEY='sk-ant-...'\n"
            "\n"
            "毎回設定するのが面倒な場合は ~/.zshrc に追記してください。\n"
            "キーは担当教員から配布されます。",
            style="error",
        )
        sys.exit(1)

    user_message = f"{COURSE_CONTEXT}\n\n{exercise_context}\n\n## 学生の質問\n{question}".strip()

    if verbose:
        print(f"\n[送信するコンテキスト文字数: {len(user_message)} 字]\n")

    client = anthropic.Anthropic(api_key=api_key)

    if verbose:
        print("AIに質問中...\n")

    message = client.messages.create(
        model=model,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    return message.content[0].text


# ──────────────────────────────────────────────
# 表示ユーティリティ
# ──────────────────────────────────────────────

def _print_box(text, style="info"):
    width = 66
    icons = {"info": "💬", "error": "❌", "answer": "🤖"}
    icon = icons.get(style, "")
    print(f"\n{'─' * width}")
    if icon:
        print(f"  {icon}")
    for line in text.splitlines():
        wrapped = textwrap.fill(line, width=width - 4) if len(line) > width - 4 else line
        for wl in (wrapped.splitlines() or [""]):
            print(f"  {wl}")
    print(f"{'─' * width}\n")


# ──────────────────────────────────────────────
# メイン
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="授業専用AIチャットボット（層2）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
            使い方の例:
              cd 第03回_DuckDBによるデータ集計/
              python ../ask.py "GROUP BY の後に WHERE は書けますか？"

              python ask.py --session 7 "k-means の k はどうやって決めますか？"

              python ../ask.py "KeyError: 'happiness_score' というエラーが出ました"
        """),
    )
    parser.add_argument("question", help="質問内容（文字列）")
    parser.add_argument(
        "--session", "-s", type=int, metavar="N",
        help="何回目の演習か（省略時はカレントディレクトリから自動検出）",
    )
    parser.add_argument(
        "--model", "-m", default="claude-haiku-4-5-20251001",
        help="使用するモデル名（デフォルト: claude-haiku-4-5-20251001）",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="送信コンテキストの文字数などを表示",
    )
    args = parser.parse_args()

    # 演習回数の特定
    session_num = args.session or detect_session_from_cwd()
    base_dir = Path(__file__).parent

    if session_num:
        session_label = SESSION_NAMES.get(session_num, f"第{session_num}回")
        print(f"\n📚 コンテキスト: {session_label}")
    else:
        print("\n📚 コンテキスト: コース共通（演習回を特定できませんでした。--session N で指定できます）")

    # 演習コンテキストの読み込み
    exercise_context = ""
    if session_num:
        exercise_context = load_exercise_context(session_num, base_dir)
        if args.verbose and exercise_context:
            print(f"[exercise.py + lecture.md を読み込みました]")

    # API 呼び出し
    try:
        answer = ask_claude(args.question, exercise_context, args.model, args.verbose)
    except Exception as e:
        _print_box(f"APIエラーが発生しました:\n{e}", style="error")
        sys.exit(1)

    # 回答表示
    _print_box(answer, style="answer")

    # 固定フッター
    print("  ❓ それでも解決しない場合は、以下をLMSの質問板に貼り付けてください:")
    print("     ① エラーメッセージ全文")
    print("     ② 該当するコード（前後5行程度）")
    print("     ③ ask.py に何を聞いたか\n")


if __name__ == "__main__":
    main()
