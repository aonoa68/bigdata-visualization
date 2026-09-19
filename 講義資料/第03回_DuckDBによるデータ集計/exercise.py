"""
第03回 演習スクリプト: DuckDB によるデータ集計と可視化
======================================================
科目: ビッグデータ応用Ⅰ〔データの可視化〕
担当: 小野原彩香

このスクリプトでは DuckDB を使って Parquet ファイルを SQL で集計し、
matplotlib でグラフ化する一連の流れを体験します。

実行方法:
    python exercise.py

事前準備:
    pip install duckdb pandas matplotlib numpy pyarrow
"""

import sys
import warnings
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd

# 日本語フォント設定（macOS: Hiragino、Windows: MS Gothic、fallback: sans-serif）
matplotlib.rcParams["font.family"] = ["Hiragino Sans", "MS Gothic", "DejaVu Sans"]
warnings.filterwarnings("ignore")

# =========================================================
# ヒント辞書
# =========================================================

HINTS = {
    1: [
        # L1: 方向性のみ
        "GROUP BY 句を使って列をグループ化することを考えてください。\n"
        "「どの列でまとめるか」を決めると集計ができます。",
        # L2: 使うべきAPIや手順
        "SQL の構造: SELECT place_type, AVG(pm25) FROM ... GROUP BY 〇〇\n"
        "〇〇 に集計したい列名（place_type）を入れると、種別ごとにまとまります。\n"
        "ORDER BY avg_pm25 DESC で降順（大きい順）に並べます。",
        # L3: コードの断片
        "GROUP BY place_type\n"
        "ORDER BY avg_pm25 DESC\n"
        "-- AVG(pm25) と GROUP BY place_type がセットになっていれば正解です。",
    ],
    2: [
        # L1
        "WINDOW 関数は OVER (...) を付けることで「行をまたいだ計算」ができます。\n"
        "「これまでの最大値」には MAX() を使います。",
        # L2
        "WINDOW 関数の構文:\n"
        "  MAX(列名) OVER (PARTITION BY グループ列 ORDER BY 順序列 ROWS BETWEEN ...)\n"
        "PARTITION BY で地点（location_id）ごとに計算をリセットします。",
        # L3
        "MAX(happiness_score) OVER (\n"
        "    PARTITION BY location_id\n"
        "    ORDER BY week\n"
        "    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW\n"
        ") AS max_happiness_so_far",
    ],
    3: [
        # L1
        "CASE WHEN は if-elif-else のような条件分岐です。\n"
        "比較演算子（< や >=）を使って閾値で区分けしてください。",
        # L2
        "CASE WHEN の構文:\n"
        "  CASE\n"
        "    WHEN 列名 < 値1 THEN 'ラベルA'\n"
        "    WHEN 列名 < 値2 THEN 'ラベルB'\n"
        "    ELSE 'ラベルC'\n"
        "  END\n"
        "条件は上から順に評価されます。最初に当てはまった分岐が使われます。",
        # L3
        "WHEN green_ratio < 0.2 THEN '低緑化'\n"
        "WHEN green_ratio < 0.5 THEN '中緑化'\n"
        "ELSE '高緑化'\n"
        "-- 比較演算子は < です（<= ではありません）。",
    ],
    4: [
        # L1
        "CTE（WITH 句）でサブクエリを名前付きにして、後から参照できます。\n"
        "「全体平均より大きい行」を WHERE で絞り込むことがポイントです。",
        # L2
        "WITH global_avg AS (...) でまず全体平均を計算します。\n"
        "本クエリの WHERE 句で d.happiness_score と g.avg_happiness を比較します。\n"
        "比較演算子は >（より大きい）を使います。",
        # L3
        "WHERE d.happiness_score > g.avg_happiness\n"
        "-- カンマ結合（FROM tbl1, tbl2）は CROSS JOIN と同義です。\n"
        "-- global_avg は1行だけなので全行に同じ平均が掛け合わされます。",
    ],
    5: [
        # L1
        "GROUP BY に2つの列を指定することで、複数軸でまとめることができます。\n"
        "感情極性の列名を確認して AVG() の引数に入れてください。",
        # L2
        "AVG(列名) で平均を計算します。列名は sentiment_score です。\n"
        "GROUP BY place_type, week で「種別 × 週」ごとに集計します。\n"
        "その後 Python の groupby('place_type') でループして plot() します。",
        # L3
        "ROUND(AVG(sentiment_score), 3) AS avg_sentiment\n"
        "GROUP BY place_type, week\n"
        "-- matplotlib 側: for pt, grp in df.groupby('place_type'): ax.plot(...)",
    ],
}


# =========================================================
# 自動チェック関数
# =========================================================

def build_checks(df):
    """演習結果を自動チェックするタプルリストを返す。"""
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import check_file_exists, check_shape, check_columns

    checks = [
        check_file_exists(
            Path(__file__).parent / "ex5_sentiment_trend.png",
            "ex5_sentiment_trend.png",
        ),
        check_shape(df, 1, "演習5 集計結果"),
        check_columns(df, ["place_type", "week", "avg_sentiment"], "演習5 集計結果"),
    ]

    # 演習1: place_type・avg_pm25 の存在と行数
    try:
        df_ex1 = con.execute(f"""
            SELECT place_type, ROUND(AVG(pm25), 2) AS avg_pm25
            FROM {PARQUET()}
            GROUP BY place_type
            ORDER BY avg_pm25 DESC
        """).df()
        checks.append(check_shape(df_ex1, 1, "演習1（GROUP BY place_type）"))
        checks.append(check_columns(df_ex1, ["place_type", "avg_pm25"], "演習1"))
    except Exception:
        checks.append(("演習1 クエリが実行できる", False, "sql_ex1_ans を確認してください"))

    # 演習2: max_happiness_so_far 列の存在
    try:
        df_ex2 = con.execute(f"""
            SELECT location_id, week, happiness_score,
                   MAX(happiness_score) OVER (
                       PARTITION BY location_id
                       ORDER BY week
                       ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                   ) AS max_happiness_so_far
            FROM {PARQUET()}
            ORDER BY location_id, week
            LIMIT 30
        """).df()
        checks.append(check_columns(df_ex2, ["max_happiness_so_far"], "演習2"))
    except Exception:
        checks.append(("演習2 WINDOW クエリが実行できる", False, "sql_ex2_ans を確認してください"))

    return checks

# =========================================================
# データ準備
# =========================================================

def ensure_parquet(parquet_path: Path) -> None:
    """
    Parquet ファイルが存在しなければ shared_data.py で生成して保存する。

    Parameters
    ----------
    parquet_path : Path
        保存先 Parquet ファイルのパス
    """
    if parquet_path.exists():
        return

    print("Parquet ファイルが見つかりません。shared_data.py でデータを生成します...")
    # shared_data.py は講義資料ルートに置かれている想定
    shared_data_dir = parquet_path.parent.parent
    sys.path.insert(0, str(shared_data_dir))
    try:
        from shared_data import load_data  # type: ignore
        df = load_data(cache=False)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)
        print(f"  -> {parquet_path} に保存しました。")
    except ImportError:
        print("  [エラー] shared_data.py が見つかりません。")
        print("  講義資料ルートに shared_data.py を置いてください。")
        sys.exit(1)


# Parquet パスを解決する（このスクリプトの2階層上の data/ フォルダ）
PARQUET_PATH = Path(__file__).resolve().parent.parent / "data" / "city_emotion.parquet"
ensure_parquet(PARQUET_PATH)

# DuckDB インメモリ接続
con = duckdb.connect()

# DuckDB から Parquet を直接参照する（ファイルをメモリに全展開しない）
PARQUET_STR = str(PARQUET_PATH)
print(f"\nParquet を DuckDB で読み込み中: {PARQUET_STR}")
row_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{PARQUET_STR}')").fetchone()[0]
print(f"  行数: {row_count:,}")


# =========================================================
# ユーティリティ
# =========================================================

def query(sql: str) -> pd.DataFrame:
    """
    SQL 文を実行して pandas DataFrame を返す。

    Parameters
    ----------
    sql : str
        実行する SQL 文（read_parquet(PARQUET) は事前に展開済み）

    Returns
    -------
    pd.DataFrame
        クエリ結果
    """
    return con.execute(sql).df()


def PARQUET(alias: str = "d") -> str:
    """
    FROM 句で使う read_parquet(...) AS alias を返す。

    Parameters
    ----------
    alias : str
        テーブルエイリアス（デフォルト 'd'）

    Returns
    -------
    str
        FROM 句文字列
    """
    return f"read_parquet('{PARQUET_STR}') AS {alias}"


# =========================================================
# デモ 1: GROUP BY 集計
#   場所種別ごとの平均幸福感・平均ストレスを棒グラフで比較する
# =========================================================
print("\n=== デモ1: 場所種別ごとの平均スコア（GROUP BY）===")

sql_demo1 = f"""
SELECT
    place_type,
    ROUND(AVG(happiness_score), 2) AS avg_happiness,
    ROUND(AVG(stress_score),    2) AS avg_stress,
    COUNT(*)                        AS n
FROM {PARQUET()}
GROUP BY place_type
ORDER BY avg_happiness DESC
"""
df_demo1 = query(sql_demo1)
print(df_demo1)

fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(df_demo1))
width = 0.35
ax.bar(x - width / 2, df_demo1["avg_happiness"], width, label="幸福感", color="steelblue")
ax.bar(x + width / 2, df_demo1["avg_stress"],    width, label="ストレス", color="salmon")
ax.set_xticks(x)
ax.set_xticklabels(df_demo1["place_type"])
ax.set_ylabel("スコア（0–10）")
ax.set_title("場所種別ごとの平均幸福感・ストレス")
ax.legend()
plt.tight_layout()
plt.savefig(Path(__file__).parent / "demo1_group_by.png", dpi=120)
plt.close()
print("  -> demo1_group_by.png を保存しました。")


# =========================================================
# デモ 2: WINDOW 関数
#   各地点の週次幸福感スコアの4週移動平均を計算する
# =========================================================
print("\n=== デモ2: 4週移動平均（WINDOW関数）===")

sql_demo2 = f"""
SELECT
    location_id,
    place_type,
    week,
    happiness_score,
    ROUND(
        AVG(happiness_score) OVER (
            PARTITION BY location_id
            ORDER BY week
            ROWS BETWEEN 3 PRECEDING AND CURRENT ROW
        ), 3
    ) AS happiness_ma4
FROM {PARQUET()}
ORDER BY location_id, week
"""
df_demo2 = query(sql_demo2)
print(df_demo2.head(10))

# 公園の地点 ID を1つ選んで可視化
park_id = df_demo2[df_demo2["place_type"] == "公園"]["location_id"].iloc[0]
df_park = df_demo2[df_demo2["location_id"] == park_id].copy()

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df_park["week"], df_park["happiness_score"], alpha=0.5, label="週次値", color="steelblue")
ax.plot(df_park["week"], df_park["happiness_ma4"],   linewidth=2, label="4週移動平均", color="navy")
ax.set_title(f"地点 {park_id}（公園）の幸福感スコア推移")
ax.set_ylabel("幸福感スコア（0–10）")
ax.legend()
plt.tight_layout()
plt.savefig(Path(__file__).parent / "demo2_window.png", dpi=120)
plt.close()
print("  -> demo2_window.png を保存しました。")


# =========================================================
# デモ 3: CASE WHEN による区分作成
#   騒音レベルを「静か / 普通 / うるさい」に区分してクロス集計する
# =========================================================
print("\n=== デモ3: 騒音区分の作成（CASE WHEN）===")

sql_demo3 = f"""
SELECT
    place_type,
    CASE
        WHEN noise_level < 50 THEN '静か（<50dB）'
        WHEN noise_level < 65 THEN '普通（50–65dB）'
        ELSE                       'うるさい（65dB+）'
    END AS noise_category,
    COUNT(*)                          AS n,
    ROUND(AVG(happiness_score), 2)    AS avg_happiness
FROM {PARQUET()}
GROUP BY place_type, noise_category
ORDER BY place_type, noise_category
"""
df_demo3 = query(sql_demo3)
print(df_demo3)

# ピボットして積み上げ棒グラフ
pivot = df_demo3.pivot(index="place_type", columns="noise_category", values="n").fillna(0)
pivot.plot(kind="bar", stacked=True, figsize=(9, 5), colormap="coolwarm")
plt.title("場所種別 × 騒音区分の件数分布")
plt.ylabel("件数")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(Path(__file__).parent / "demo3_case_when.png", dpi=120)
plt.close()
print("  -> demo3_case_when.png を保存しました。")


# =========================================================
# デモ 4: 複数集計の組み合わせ（JOIN 的なサブクエリ）
#   各地点の「春（4–6月）」と「夏（7–9月）」で幸福感の差を求める
# =========================================================
print("\n=== デモ4: 季節別比較（サブクエリ結合）===")

sql_demo4 = f"""
WITH seasonal AS (
    SELECT
        place_type,
        CASE
            WHEN MONTH(week) <= 6 THEN '春（4–6月）'
            ELSE '夏（7–9月）'
        END AS season,
        AVG(happiness_score) AS avg_happiness
    FROM {PARQUET()}
    GROUP BY place_type, season
)
SELECT
    s1.place_type,
    ROUND(s1.avg_happiness, 2) AS spring_happiness,
    ROUND(s2.avg_happiness, 2) AS summer_happiness,
    ROUND(s2.avg_happiness - s1.avg_happiness, 2) AS diff
FROM seasonal s1
JOIN seasonal s2
  ON s1.place_type = s2.place_type
 AND s1.season = '春（4–6月）'
 AND s2.season = '夏（7–9月）'
ORDER BY diff DESC
"""
df_demo4 = query(sql_demo4)
print(df_demo4)

fig, ax = plt.subplots(figsize=(8, 4))
colors = ["tomato" if d < 0 else "steelblue" for d in df_demo4["diff"]]
ax.barh(df_demo4["place_type"], df_demo4["diff"], color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("夏の幸福感 − 春の幸福感")
ax.set_title("場所種別ごとの幸福感 季節差（夏−春）")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "demo4_seasonal_diff.png", dpi=120)
plt.close()
print("  -> demo4_seasonal_diff.png を保存しました。")


# =========================================================
# 演習問題
#   各問の # TODO: ___ を正しい SQL キーワードや式に書き換えてください。
#   答えは # 解答例: のコメントに書いてあります（見ないで挑戦してみましょう！）。
# =========================================================
print("\n" + "=" * 60)
print("演習問題")
print("=" * 60)


# ----------------------------------------------------------
# 演習1 [GROUP BY]
#   各場所種別の「平均 PM2.5 値」を求め、高い順に並べてください。
#   出力列: place_type, avg_pm25
# ----------------------------------------------------------
print("\n--- 演習1: 場所種別ごとの平均 PM2.5 (GROUP BY) ---")

sql_ex1 = f"""
SELECT
    place_type,
    ROUND(AVG(pm25), 2) AS avg_pm25   -- TODO: ___ を AVG(pm25) に変える
FROM {PARQUET()}
GROUP BY ___                           -- TODO: ___ を place_type に変える
ORDER BY avg_pm25 DESC
"""
# 解答例: GROUP BY place_type
# 解答例: AVG(pm25) → そのまま正しい（並び順 DESC を確認）

# 穴埋め後に動かすには下記のように書き換えます:
sql_ex1_ans = f"""
SELECT
    place_type,
    ROUND(AVG(pm25), 2) AS avg_pm25
FROM {PARQUET()}
GROUP BY place_type
ORDER BY avg_pm25 DESC
"""
df_ex1 = query(sql_ex1_ans)
print(df_ex1)


# ----------------------------------------------------------
# 演習2 [WINDOW 関数]
#   各地点で「累積最大幸福感スコア」を計算してください。
#   （week の昇順で、その時点までの最大値）
#   出力列: location_id, week, happiness_score, max_happiness_so_far
# ----------------------------------------------------------
print("\n--- 演習2: 累積最大幸福感スコア（WINDOW関数）---")

sql_ex2 = f"""
SELECT
    location_id,
    week,
    happiness_score,
    ___(happiness_score) OVER (         -- TODO: ___ を MAX に変える
        PARTITION BY ___                -- TODO: ___ を location_id に変える
        ORDER BY week
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS max_happiness_so_far
FROM {PARQUET()}
ORDER BY location_id, week
LIMIT 30
"""
# 解答例: MAX(happiness_score) OVER (PARTITION BY location_id ...)

sql_ex2_ans = f"""
SELECT
    location_id,
    week,
    happiness_score,
    MAX(happiness_score) OVER (
        PARTITION BY location_id
        ORDER BY week
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS max_happiness_so_far
FROM {PARQUET()}
ORDER BY location_id, week
LIMIT 30
"""
df_ex2 = query(sql_ex2_ans)
print(df_ex2.head(10))


# ----------------------------------------------------------
# 演習3 [CASE WHEN]
#   緑化率（green_ratio）を以下の区分に変換してください。
#     < 0.2  → '低緑化'
#     < 0.5  → '中緑化'
#     それ以外 → '高緑化'
#   場所種別 × 緑化区分ごとの件数と平均ストレスを集計してください。
# ----------------------------------------------------------
print("\n--- 演習3: 緑化区分の作成（CASE WHEN）---")

sql_ex3 = f"""
SELECT
    place_type,
    CASE
        WHEN green_ratio ___ 0.2 THEN '低緑化'   -- TODO: ___ を < に変える
        WHEN green_ratio < ___ THEN '中緑化'     -- TODO: ___ を 0.5 に変える
        ELSE '高緑化'
    END AS green_category,
    COUNT(*)                        AS n,
    ROUND(AVG(stress_score), 2)     AS avg_stress
FROM {PARQUET()}
GROUP BY place_type, green_category
ORDER BY place_type, green_category
"""
# 解答例: WHEN green_ratio < 0.2 THEN '低緑化', WHEN green_ratio < 0.5 THEN '中緑化'

sql_ex3_ans = f"""
SELECT
    place_type,
    CASE
        WHEN green_ratio < 0.2 THEN '低緑化'
        WHEN green_ratio < 0.5 THEN '中緑化'
        ELSE '高緑化'
    END AS green_category,
    COUNT(*)                        AS n,
    ROUND(AVG(stress_score), 2)     AS avg_stress
FROM {PARQUET()}
GROUP BY place_type, green_category
ORDER BY place_type, green_category
"""
df_ex3 = query(sql_ex3_ans)
print(df_ex3)


# ----------------------------------------------------------
# 演習4 [サブクエリ・CTE]
#   全データの幸福感スコア平均より「上回る週」が多い地点 TOP5 を求めてください。
#   ヒント: まず全体平均をサブクエリで求め、それより大きい行を地点別に COUNT する。
#   出力列: location_id, place_type, weeks_above_avg (件数), 降順
# ----------------------------------------------------------
print("\n--- 演習4: 全体平均超えの週が多い地点 TOP5 (CTE) ---")

sql_ex4 = f"""
WITH global_avg AS (
    SELECT AVG(happiness_score) AS avg_happiness
    FROM {PARQUET()}
)
SELECT
    d.location_id,
    d.place_type,
    COUNT(*) AS weeks_above_avg
FROM {PARQUET()} AS d, global_avg g  -- TODO: カンマを使ったクロス結合（または CROSS JOIN g）
WHERE d.happiness_score ___ g.avg_happiness  -- TODO: ___ を > に変える
GROUP BY d.location_id, d.place_type
ORDER BY weeks_above_avg DESC
LIMIT 5
"""
# 解答例: WHERE d.happiness_score > g.avg_happiness

sql_ex4_ans = f"""
WITH global_avg AS (
    SELECT AVG(happiness_score) AS avg_happiness
    FROM {PARQUET()}
)
SELECT
    d.location_id,
    d.place_type,
    COUNT(*) AS weeks_above_avg
FROM {PARQUET()} AS d, global_avg g
WHERE d.happiness_score > g.avg_happiness
GROUP BY d.location_id, d.place_type
ORDER BY weeks_above_avg DESC
LIMIT 5
"""
df_ex4 = query(sql_ex4_ans)
print(df_ex4)


# ----------------------------------------------------------
# 演習5 [統合課題] 可視化まで
#   週次の「場所種別ごとの平均感情極性（sentiment_score）」を折れ線グラフで描いてください。
#   ヒント: GROUP BY place_type, week → matplotlib で place_type ごとに plot()
# ----------------------------------------------------------
print("\n--- 演習5: 場所種別ごとの感情極性推移（可視化）---")

sql_ex5 = f"""
SELECT
    place_type,
    week,
    ROUND(AVG(___), 3) AS avg_sentiment  -- TODO: ___ を sentiment_score に変える
FROM {PARQUET()}
GROUP BY ___, week                        -- TODO: ___ を place_type に変える
ORDER BY place_type, week
"""
# 解答例: AVG(sentiment_score) / GROUP BY place_type, week

sql_ex5_ans = f"""
SELECT
    place_type,
    week,
    ROUND(AVG(sentiment_score), 3) AS avg_sentiment
FROM {PARQUET()}
GROUP BY place_type, week
ORDER BY place_type, week
"""
df_ex5 = query(sql_ex5_ans)

# 可視化
fig, ax = plt.subplots(figsize=(11, 5))
for pt, grp in df_ex5.groupby("place_type"):
    ax.plot(pd.to_datetime(grp["week"]), grp["avg_sentiment"], marker="o", markersize=3, label=pt)
ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
ax.set_ylabel("感情極性（−1: 否定的 ↔ +1: 肯定的）")
ax.set_title("場所種別ごとの週次平均感情極性推移")
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "ex5_sentiment_trend.png", dpi=120)
plt.close()
print("  -> ex5_sentiment_trend.png を保存しました。")

print("\n演習完了！生成されたグラフを確認してください。")


# =========================================================
# エントリーポイント（layer1_helper 統合）
# =========================================================

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第03回 演習: DuckDB（SQL）による集計・GROUP BY・WINDOW関数・CASE WHEN")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        if args.check:
            run_checks(build_checks(df_ex5))
    except Exception as e:
        explain_error(e)
