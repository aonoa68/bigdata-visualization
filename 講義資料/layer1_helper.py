"""
layer1_helper.py  —  AI子守り 層1 ユーティリティ

各演習スクリプトで使う共通機能:
  --hint N [--level L]  : 演習Nのヒントをレベルごとに表示
  --check               : 出力ファイルと計算結果を自動チェック
  エラー発生時          : 日本語で原因と対処を表示

使い方（各 exercise.py の末尾付近）:
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    HINTS = {
        1: ["方向性ヒント", "具体的なAPIヒント", "コード例に近いヒント"],
        ...
    }

    def build_checks(df):
        return [
            ("説明", 条件式, "失敗時のアドバイス"),
            ...
        ]

    if __name__ == "__main__":
        parser = make_parser("第XX回 演習")
        args = parser.parse_args()
        if args.hint:
            show_hint(HINTS, args.hint, level=args.level)
            sys.exit(0)
        try:
            df = load_data()
            main(df)
            if args.check:
                run_checks(build_checks(df))
        except Exception as e:
            explain_error(e)
"""

import sys
import argparse
from pathlib import Path


# ──────────────────────────────────────────────
# パーサー
# ──────────────────────────────────────────────

def make_parser(description="演習スクリプト"):
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "使い方の例:\n"
            "  python exercise.py             通常実行\n"
            "  python exercise.py --hint 2    演習2のヒントを表示\n"
            "  python exercise.py --hint 2 --level 2  より詳しいヒント\n"
            "  python exercise.py --check     出力を自動チェック\n"
        ),
    )
    parser.add_argument(
        "--hint", type=int, metavar="N",
        help="演習Nのヒントを表示（例: --hint 3）",
    )
    parser.add_argument(
        "--level", type=int, default=1, choices=[1, 2, 3],
        help="ヒントの詳しさ: 1=方向性, 2=具体的なAPI, 3=コード例（デフォルト: 1）",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="出力ファイルと計算結果を自動チェック",
    )
    return parser


# ──────────────────────────────────────────────
# ヒント表示
# ──────────────────────────────────────────────

_LEVEL_LABELS = {1: "方向性", 2: "具体的なAPI・手順", 3: "コード例"}
_LEVEL_ICONS  = {1: "🔹", 2: "🔶", 3: "💡"}


def show_hint(hints, n, level=1):
    """
    hints: {演習番号: [レベル1文字列, レベル2文字列, レベル3文字列]}
    n    : 演習番号 (int)
    level: 1〜3（レベル3が最も具体的）
    """
    if n not in hints:
        max_n = max(hints.keys()) if hints else 0
        _box(f"演習{n}のヒントは登録されていません（1〜{max_n}を指定してください）")
        return

    levels = hints[n]
    show_up_to = min(level, len(levels))

    lines = [f"  演習{n} ヒント"]
    for i in range(show_up_to):
        label = _LEVEL_LABELS.get(i + 1, f"レベル{i+1}")
        icon  = _LEVEL_ICONS.get(i + 1, "  ")
        lines.append(f"")
        lines.append(f"  {icon} [{label}]")
        for ln in levels[i].strip().splitlines():
            lines.append(f"      {ln}")

    if level < len(levels):
        lines.append("")
        lines.append(f"  → さらに詳しいヒントは  --hint {n} --level {level + 1}")

    _box("\n".join(lines))


def _box(text):
    width = 64
    print("\n" + "═" * width)
    for line in text.splitlines():
        print(line)
    print("═" * width + "\n")


# ──────────────────────────────────────────────
# 自動チェック
# ──────────────────────────────────────────────

def run_checks(checks):
    """
    checks: [(説明str, 合否bool, 失敗時アドバイスstr), ...]
    """
    passed, failed = 0, 0
    lines = ["  自動チェック結果", ""]
    for desc, ok, advice in checks:
        if ok:
            lines.append(f"  ✅  {desc}")
            passed += 1
        else:
            lines.append(f"  ❌  {desc}")
            lines.append(f"        → {advice}")
            failed += 1

    lines.append("")
    lines.append(f"  {passed} 項目合格 / {failed} 項目要確認")
    if failed == 0:
        lines.append("  全項目クリア！提出できます。")
    else:
        lines.append("  ❌ 項目を修正してから再度 --check を実行してください。")

    _box("\n".join(lines))
    if failed > 0:
        sys.exit(1)


def check_file_exists(path, label=None):
    """ファイル存在チェック用のタプルを返す便利関数。"""
    p = Path(path)
    name = label or p.name
    return (
        f"{name} が生成されている",
        p.exists() and p.stat().st_size > 0,
        f"`python exercise.py` を実行して {name} を生成してください",
    )


def check_shape(df, min_rows, label="DataFrame"):
    """行数チェック用タプルを返す。"""
    ok = df is not None and len(df) >= min_rows
    return (
        f"{label} の行数が {min_rows} 以上ある",
        ok,
        f"データが少なすぎます（現在 {len(df) if df is not None else 0} 行）。"
        "shared_data.py を再実行してデータを生成してください",
    )


def check_columns(df, cols, label="DataFrame"):
    """必須列の存在チェック用タプルを返す。"""
    missing = [c for c in cols if c not in df.columns]
    return (
        f"{label} に必要な列がある（{', '.join(cols)}）",
        len(missing) == 0,
        f"列 {missing} が見つかりません。load_data() の戻り値を確認してください",
    )


# ──────────────────────────────────────────────
# エラー日本語解説
# ──────────────────────────────────────────────

_ERROR_TIPS = [
    ("ModuleNotFoundError", lambda m: (
        "ライブラリが見つかりません。\n"
        f"      ターミナルで次を実行してください:\n"
        f"        pip install {_extract_module(m)}"
    )),
    ("FileNotFoundError", lambda m: (
        "ファイルが見つかりません。\n"
        "      ① `shared_data.py` が一つ上のフォルダにあるか確認\n"
        "      ② `python shared_data.py` を先に実行してデータを生成"
    )),
    ("KeyError", lambda m: (
        f"列名またはキー {m} が存在しません。\n"
        "      df.columns を表示して正しい列名を確認してください。"
    )),
    ("ValueError", lambda m: (
        "値の形式が合いません。\n"
        "      数値が期待される場所に文字列が入っていないか確認してください。"
    )),
    ("MemoryError", lambda _: (
        "メモリ不足です。\n"
        "      Polars の LazyFrame や DuckDB でデータを絞り込んでから処理してください。"
    )),
    ("UnicodeDecodeError", lambda _: (
        "文字コードエラーです。\n"
        "      ファイルを開く際に `encoding='utf-8'` を指定してください。"
    )),
    ("AttributeError", lambda m: (
        f"属性またはメソッド {m} が見つかりません。\n"
        "      変数の型（type(変数) を表示）が意図通りか確認してください。"
    )),
]


def _extract_module(msg):
    import re
    m = re.search(r"No module named '([^']+)'", msg)
    return m.group(1) if m else "<ライブラリ名>"


def explain_error(e):
    """例外を受け取り、日本語で原因と対処を表示してexit(1)する。"""
    name = type(e).__name__
    msg  = str(e)

    tip = None
    for exc_type, tip_fn in _ERROR_TIPS:
        if exc_type in name:
            tip = tip_fn(msg)
            break

    lines = [
        f"  ❌ エラーが発生しました: {name}",
        f"     メッセージ: {msg}",
        "",
    ]
    if tip:
        lines.append("  💡 対処法:")
        for ln in tip.splitlines():
            lines.append(f"  {ln}")
    else:
        lines += [
            "  💡 対処法（一般）:",
            "      1. エラーメッセージの最後の行を読む（どのファイルの何行目か）",
            "      2. その行のコードを確認する",
            f"     3. 解決しない場合は LMS の質問板に貼り付けて投稿する",
        ]

    _box("\n".join(lines))
    sys.exit(1)
