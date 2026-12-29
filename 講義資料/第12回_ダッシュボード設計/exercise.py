"""
第12回 演習スクリプト
テーマ: ダッシュボード設計の原則に基づき、KPIを効果的に伝えるレイアウトを設計する

実行方法:
    python exercise.py
    → ブラウザで http://localhost:8050 を開く

依存ライブラリ:
    pip install dash plotly pandas numpy

共有データ(shared_data.py)がない場合は、自動でサンプルデータを生成する。
"""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

from dash import Dash, dcc, html, Input, Output
import plotly.graph_objects as go
import plotly.express as px

# ---------------------------------------------------------------------------
# データ読み込み
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """
    共有データを読み込む。
    shared_data.py が見つからない場合はサンプルデータを返す。

    Returns
    -------
    pd.DataFrame
        都市空間×感情データ
    """
    parent = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(parent))
    try:
        from shared_data import load_data as _load
        return _load()
    except ImportError:
        print("[情報] shared_data.py が見つかりません。サンプルデータを使用します。")
        return generate_sample_data()


def generate_sample_data(seed: int = 42) -> pd.DataFrame:
    """
    フォールバック用サンプルデータを生成する。

    Parameters
    ----------
    seed : int
        乱数シード

    Returns
    -------
    pd.DataFrame
        演習用サンプルデータ
    """
    rng = np.random.default_rng(seed)
    place_types = ["公園", "駅前", "商業施設", "住宅地", "オフィス街"]
    weeks = pd.date_range("2024-04-01", periods=24, freq="W-MON")

    rows = []
    for loc_id in range(1, 51):
        pt = rng.choice(place_types)
        for week in weeks:
            t = weeks.get_loc(week)
            season = np.sin(2 * np.pi * t / 52)
            temp = 12 + 12 * season + rng.normal(0, 2)
            noise = rng.uniform(40, 80)
            green = rng.uniform(0.05, 0.75)
            crowd = rng.uniform(0.1, 0.9)
            pm25 = rng.uniform(5, 35)
            happiness = np.clip(6.0 + season + rng.normal(0, 0.8), 0, 10)
            stress = np.clip(5.0 - 0.5 * season + rng.normal(0, 0.8), 0, 10)
            sentiment = np.clip((happiness - stress) / 10 + rng.normal(0, 0.05), -1, 1)
            rows.append({
                "location_id": loc_id,
                "place_type": pt,
                "week": week,
                "temperature": round(float(temp), 1),
                "noise_level": round(float(noise), 1),
                "green_ratio": round(float(green), 3),
                "crowd_density": round(float(crowd), 3),
                "pm25": round(float(pm25), 1),
                "happiness_score": round(float(happiness), 2),
                "stress_score": round(float(stress), 2),
                "sentiment_score": round(float(sentiment), 3),
                "visit_count": int(np.clip(crowd * 500 + rng.normal(0, 30), 0, None)),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# グラフ生成関数
# ---------------------------------------------------------------------------

def make_kpi_cards(df: pd.DataFrame) -> html.Div:
    """
    KPIカードを生成する（平均幸福感スコア、ストレス高地点数）。

    Parameters
    ----------
    df : pd.DataFrame
        フィルタ済みデータ

    Returns
    -------
    html.Div
        KPIカードを含む Dash レイアウト要素
    """
    avg_happiness = df["happiness_score"].mean()
    # ストレス高地点: 地点ごとのストレス平均が、表示中データの地点平均+1を超える地点数
    loc_stress = df.groupby("location_id")["stress_score"].mean()
    global_stress_mean = loc_stress.mean()
    high_stress_count = int((loc_stress > global_stress_mean + 1.0).sum())

    n_points = df["location_id"].nunique()
    date_range = f"{df['week'].min().strftime('%Y/%m/%d')} 〜 {df['week'].max().strftime('%Y/%m/%d')}"

    card_style = {
        "background": "#ffffff",
        "border": "1px solid #e0e0e0",
        "borderRadius": "8px",
        "padding": "20px",
        "textAlign": "center",
        "flex": "1",
        "margin": "0 10px",
        "boxShadow": "0 2px 4px rgba(0,0,0,0.08)",
    }
    value_style = {"fontSize": "2.5rem", "fontWeight": "bold", "margin": "8px 0"}
    label_style = {"fontSize": "0.9rem", "color": "#666", "marginBottom": "4px"}
    sub_style = {"fontSize": "0.8rem", "color": "#999"}

    return html.Div([
        # カード1: 平均幸福感スコア
        html.Div([
            html.P("平均幸福感スコア", style=label_style),
            html.P(f"{avg_happiness:.2f}", style={**value_style, "color": "#2196F3"}),
            html.P("/ 10点満点", style=sub_style),
        ], style=card_style),
        # カード2: ストレス高地点数
        html.Div([
            html.P("ストレス高地点数", style=label_style),
            html.P(f"{high_stress_count}", style={**value_style, "color": "#F44336"}),
            html.P(f"/ {n_points} 地点中（選択中の地点の平均+1を超える）", style=sub_style),
        ], style=card_style),
        # カード3: 集計期間
        html.Div([
            html.P("対象地点数", style=label_style),
            html.P(f"{n_points}", style={**value_style, "color": "#4CAF50"}),
            html.P(f"地点 | {date_range}", style=sub_style),
        ], style=card_style),
    ], style={"display": "flex", "flexDirection": "row", "margin": "10px 0"})


def make_boxplot(df: pd.DataFrame) -> go.Figure:
    """
    場所種別の感情スコア箱ひげ図を生成する。

    Parameters
    ----------
    df : pd.DataFrame
        フィルタ済みデータ

    Returns
    -------
    go.Figure
        Plotlyフィギュアオブジェクト
    """
    fig = px.box(
        df,
        x="place_type",
        y="happiness_score",
        color="place_type",
        title="場所種別 × 幸福感スコア分布",
        labels={"place_type": "場所種別", "happiness_score": "幸福感スコア (0-10)"},
        template="plotly_white",
    )
    fig.update_layout(showlegend=False, height=350, margin=dict(t=50, b=30))
    return fig


def make_trend_line(df: pd.DataFrame) -> go.Figure:
    """
    週次トレンド折れ線グラフを生成する（happiness / stress 重ね描き）。

    Parameters
    ----------
    df : pd.DataFrame
        フィルタ済みデータ

    Returns
    -------
    go.Figure
        Plotlyフィギュアオブジェクト
    """
    agg = (
        df.groupby("week")[["happiness_score", "stress_score"]]
        .mean()
        .reset_index()
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=agg["week"], y=agg["happiness_score"],
        mode="lines+markers", name="幸福感スコア",
        line=dict(color="#2196F3", width=2),
    ))
    fig.add_trace(go.Scatter(
        x=agg["week"], y=agg["stress_score"],
        mode="lines+markers", name="ストレススコア",
        line=dict(color="#F44336", width=2),
    ))
    fig.update_layout(
        title="週次スコアトレンド",
        xaxis_title="週",
        yaxis_title="スコア (0-10)",
        template="plotly_white",
        height=350,
        legend=dict(x=0, y=1),
        margin=dict(t=50, b=30),
    )
    return fig


def make_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    特徴量相関ヒートマップを生成する。

    Parameters
    ----------
    df : pd.DataFrame
        フィルタ済みデータ

    Returns
    -------
    go.Figure
        Plotlyフィギュアオブジェクト
    """
    cols = ["temperature", "noise_level", "green_ratio", "crowd_density",
            "pm25", "happiness_score", "stress_score", "sentiment_score"]
    # データに存在する列のみ使用
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr().round(2)

    col_labels = {
        "temperature": "気温",
        "noise_level": "騒音",
        "green_ratio": "緑化率",
        "crowd_density": "混雑度",
        "pm25": "PM2.5",
        "happiness_score": "幸福感",
        "stress_score": "ストレス",
        "sentiment_score": "感情極性",
    }
    labels = [col_labels.get(c, c) for c in cols]

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=labels,
        y=labels,
        colorscale="RdBu",
        zmid=0,
        zmin=-1, zmax=1,
        text=corr.values.round(2),
        texttemplate="%{text}",
        colorbar=dict(title="相関係数"),
    ))
    fig.update_layout(
        title="特徴量間の相関",
        template="plotly_white",
        height=350,
        margin=dict(t=50, b=30, l=80, r=10),
    )
    return fig


# ---------------------------------------------------------------------------
# ダッシュボード構築
# ---------------------------------------------------------------------------

def build_app(df: pd.DataFrame) -> Dash:
    """
    4パネルのDashダッシュボードアプリを構築して返す。

    Parameters
    ----------
    df : pd.DataFrame
        全データ（コールバック内でフィルタリングされる）

    Returns
    -------
    Dash
        設定済みのDashアプリケーション
    """
    app = Dash(__name__)

    # 場所種別の選択肢
    place_options = [{"label": "全地点", "value": "全地点"}] + [
        {"label": pt, "value": pt}
        for pt in sorted(df["place_type"].unique())
    ]

    # --- レイアウト定義 ---
    app.layout = html.Div([
        # ヘッダー
        html.Div([
            html.H1(
                "都市空間×感情 ダッシュボード",
                style={"margin": "0", "fontSize": "1.5rem", "color": "#333"},
            ),
            html.P(
                "ビッグデータ応用Ⅰ | 第12回 演習",
                style={"margin": "4px 0 0 0", "color": "#888", "fontSize": "0.85rem"},
            ),
        ], style={
            "background": "#f8f9fa",
            "padding": "16px 24px",
            "borderBottom": "2px solid #dee2e6",
        }),

        # フィルターエリア
        html.Div([
            html.Label("場所種別フィルター:", style={"fontWeight": "bold", "marginRight": "12px"}),
            dcc.Dropdown(
                id="place-type-filter",
                options=place_options,
                value="全地点",
                clearable=False,
                style={"width": "200px", "display": "inline-block"},
            ),
        ], style={"padding": "12px 24px", "background": "#fff", "borderBottom": "1px solid #eee"}),

        # KPIカードエリア
        html.Div(id="kpi-cards", style={"padding": "12px 24px"}),

        # グラフエリア（2列レイアウト）
        html.Div([
            # 左列: 箱ひげ図
            html.Div([
                dcc.Graph(id="boxplot"),
            ], style={"flex": "1", "minWidth": "0", "background": "#fff",
                      "border": "1px solid #e0e0e0", "borderRadius": "8px",
                      "margin": "0 8px 16px 0", "padding": "8px"}),
            # 右列: トレンド折れ線
            html.Div([
                dcc.Graph(id="trend-line"),
            ], style={"flex": "1", "minWidth": "0", "background": "#fff",
                      "border": "1px solid #e0e0e0", "borderRadius": "8px",
                      "margin": "0 0 16px 8px", "padding": "8px"}),
        ], style={"display": "flex", "flexDirection": "row", "padding": "0 24px"}),

        # 相関ヒートマップ（全幅）
        html.Div([
            dcc.Graph(id="heatmap"),
        ], style={"background": "#fff", "border": "1px solid #e0e0e0", "borderRadius": "8px",
                  "margin": "0 24px 16px 24px", "padding": "8px"}),

    ], style={"fontFamily": "'Helvetica Neue', Arial, sans-serif", "background": "#f0f2f5", "minHeight": "100vh"})

    # --- コールバック定義 ---
    # 場所種別フィルターに連動して4つの出力を更新する

    @app.callback(
        Output("kpi-cards", "children"),
        Output("boxplot", "figure"),
        Output("trend-line", "figure"),
        Output("heatmap", "figure"),
        Input("place-type-filter", "value"),
    )
    def update_dashboard(selected_place: str):
        """
        場所種別ドロップダウンの変更に応じてダッシュボード全体を更新するコールバック。

        Parameters
        ----------
        selected_place : str
            選択された場所種別（"全地点" の場合はフィルタなし）

        Returns
        -------
        tuple
            (KPIカード要素, 箱ひげ図, トレンド折れ線, 相関ヒートマップ) のタプル
        """
        if selected_place == "全地点":
            filtered = df
        else:
            filtered = df[df["place_type"] == selected_place]

        kpi = make_kpi_cards(filtered)
        boxplot = make_boxplot(filtered)
        trend = make_trend_line(filtered)
        heatmap = make_correlation_heatmap(filtered)
        return kpi, boxplot, trend, heatmap

    return app


# ---------------------------------------------------------------------------
# メイン処理
# ---------------------------------------------------------------------------

def main() -> None:
    """ダッシュボードのエントリーポイント。"""
    print("データを読み込み中...")
    df = load_data()
    print(f"  行数: {len(df)}, 地点数: {df['location_id'].nunique()}")

    print("ダッシュボードを起動します...")
    print("ブラウザで http://localhost:8050 を開いてください。")
    app = build_app(df)
    app.run(debug=True, port=8050)


# ---------------------------------------------------------------------------
# 演習問題
# ---------------------------------------------------------------------------
"""
【演習問題】

Q1. ダッシュボードを起動し、「公園」を選択したときのKPIカードの値を記録しなさい。
    次に「オフィス街」に切り替えて比較し、差異を1〜2文で説明しなさい。

Q2. 相関ヒートマップで「幸福感」と最も強い正の相関を持つ特徴量を答えなさい。
    また「ストレス」と最も強い正の相関を持つ特徴量はどれか。

Q3. 現在の箱ひげ図は happiness_score のみを表示している。
    ユーザーが指標（happiness / stress / sentiment）を選べるように、
    フィルターにもう一つ dcc.Dropdown を追加しなさい。
    （ヒント: コールバックの Input を増やし、make_boxplot の y 引数を動的にする）

Q4. KPIカードの「ストレス高地点数」は「選択中の地点の平均+1.0を超える」を基準にしている。
    この閾値をスライダー（dcc.Slider）でユーザーが調整できるようにしなさい。
    適切な min / max / step の値を設定すること。

Q5. 現在のダッシュボードに「週次の来訪者数トレンド」グラフを追加しなさい。
    visit_count を週次合計で集計し、棒グラフ（go.Bar）で表示する。
    既存の trend-line グラフの下に配置すること。
"""

# ---------------------------------------------------------------------------
# ヒント辞書
# ---------------------------------------------------------------------------

HINTS = {
    1: [
        # L1: 方向性
        "ダッシュボードを起動してドロップダウンから '公園' と 'オフィス街' を\n"
        "それぞれ選択し、上部のKPIカードに表示される数値を書き留めましょう。",
        # L2: 使うべきAPIや手順
        "python exercise.py を実行 → ブラウザで http://localhost:8050 を開く\n"
        "ドロップダウンで場所種別を切り替えると make_kpi_cards() が再実行されます。\n"
        "確認ポイント:\n"
        "  ・平均幸福感スコア（青い数値）\n"
        "  ・ストレス高地点数（赤い数値）\n"
        "  ・対象地点数",
        # L3: コードの断片
        "# 数値を事前確認したい場合\n"
        "df = load_data()\n"
        "for pt in ['公園', 'オフィス街']:\n"
        "    sub = df[df['place_type'] == pt]\n"
        "    loc_stress = sub.groupby('location_id')['stress_score'].mean()\n"
        "    print(f'{pt}: 幸福感平均={sub[\"happiness_score\"].mean():.2f}, '\n"
        "          f'ストレス高地点={int((loc_stress > loc_stress.mean()+1).sum())}')",
    ],
    2: [
        # L1: 方向性
        "相関ヒートマップの右端列（または下端行）に注目して、\n"
        "「幸福感」と最も色が濃い（赤い＝正の相関が高い）セルを探しましょう。",
        # L2: 使うべきAPIや手順
        "make_correlation_heatmap() が go.Heatmap を生成しています。\n"
        "colorscale='RdBu' で赤が正・青が負の相関を表します。\n"
        "zmid=0 なので 0 が白色の基準になります。\n"
        "コードで確認: df[cols].corr()['happiness_score'].sort_values(ascending=False)\n"
        "注意: 感情極性は幸福感とストレスから作られた指標なので、相関が強いのは作り方によります。",
        # L3: コードの断片
        "df = load_data()\n"
        "cols = ['temperature','noise_level','green_ratio','crowd_density',\n"
        "        'pm25','happiness_score','stress_score','sentiment_score']\n"
        "cols = [c for c in cols if c in df.columns]\n"
        "corr = df[cols].corr()\n"
        "print('幸福感との相関 (上位):')\n"
        "print(corr['happiness_score'].drop('happiness_score').sort_values(ascending=False))\n"
        "print('\\nストレスとの相関 (上位):')\n"
        "print(corr['stress_score'].drop('stress_score').sort_values(ascending=False))",
    ],
    3: [
        # L1: 方向性
        "現在の箱ひげ図は happiness_score 固定です。\n"
        "新しい dcc.Dropdown を追加してユーザーが指標を選べるようにしましょう。\n"
        "コールバックの Input を1つ増やすのがポイントです。",
        # L2: 使うべきAPIや手順
        "手順:\n"
        "1. app.layout に dcc.Dropdown(id='metric-filter', ...) を追加\n"
        "   options=[{'label':'幸福感スコア','value':'happiness_score'}, ...]\n"
        "2. @app.callback の Input に Input('metric-filter','value') を追加\n"
        "3. update_dashboard() の引数に selected_metric を追加\n"
        "4. make_boxplot(filtered, y=selected_metric) のように y を動的にする",
        # L3: コードの断片
        "# レイアウトへの追加例\n"
        "dcc.Dropdown(\n"
        "    id='metric-filter',\n"
        "    options=[\n"
        "        {'label': '幸福感スコア', 'value': 'happiness_score'},\n"
        "        {'label': 'ストレススコア', 'value': 'stress_score'},\n"
        "        {'label': '感情極性', 'value': 'sentiment_score'},\n"
        "    ],\n"
        "    value='happiness_score',\n"
        "    clearable=False,\n"
        ")\n"
        "# コールバックの Input 追加例\n"
        "# Input('metric-filter', 'value')\n"
        "# make_boxplot(filtered, y=selected_metric)",
    ],
    4: [
        # L1: 方向性
        "KPIカードの閾値（現在は +1.0 固定）をユーザーが操作できる\n"
        "dcc.Slider に変えてみましょう。",
        # L2: 使うべきAPIや手順
        "手順:\n"
        "1. app.layout に dcc.Slider(id='stress-threshold', min=0, max=3, step=0.25, value=1.0) を追加\n"
        "2. @app.callback の Input に Input('stress-threshold','value') を追加\n"
        "3. update_dashboard() の引数に threshold を追加\n"
        "4. make_kpi_cards() に threshold 引数を追加して loc_stress > global_mean + threshold で使う",
        # L3: コードの断片
        "# レイアウトへの追加例\n"
        "dcc.Slider(\n"
        "    id='stress-threshold',\n"
        "    min=0.0, max=3.0, step=0.25, value=1.0,\n"
        "    marks={i/4: str(i/4) for i in range(0, 13)},\n"
        "    tooltip={'placement': 'bottom', 'always_visible': True},\n"
        ")\n"
        "# make_kpi_cards の変更例\n"
        "# def make_kpi_cards(df, threshold=1.0):\n"
        "#     high_stress_count = int((loc_stress > global_stress_mean + threshold).sum())",
    ],
    5: [
        # L1: 方向性
        "visit_count を週次で合計し、棒グラフ（go.Bar）で表示するグラフを\n"
        "既存のトレンド折れ線の下に追加しましょう。",
        # L2: 使うべきAPIや手順
        "手順:\n"
        "1. make_visit_bar(df) 関数を作成し go.Bar を返す\n"
        "   agg = df.groupby('week')['visit_count'].sum().reset_index()\n"
        "2. app.layout に dcc.Graph(id='visit-bar') を trend-line の下に追加\n"
        "3. @app.callback の Output に Output('visit-bar','figure') を追加\n"
        "4. update_dashboard() の return に make_visit_bar(filtered) を追加",
        # L3: コードの断片
        "def make_visit_bar(df):\n"
        "    agg = df.groupby('week')['visit_count'].sum().reset_index()\n"
        "    fig = go.Figure(go.Bar(\n"
        "        x=agg['week'], y=agg['visit_count'],\n"
        "        marker_color='#66BB6A',\n"
        "        name='週次来訪者数',\n"
        "    ))\n"
        "    fig.update_layout(\n"
        "        title='週次来訪者数トレンド',\n"
        "        xaxis_title='週', yaxis_title='来訪者数（合計）',\n"
        "        template='plotly_white', height=300,\n"
        "        margin=dict(t=50, b=30),\n"
        "    )\n"
        "    return fig",
    ],
}


# ---------------------------------------------------------------------------
# 自動チェック
# ---------------------------------------------------------------------------

def build_checks():
    """コールバック定義の静的チェックリストを返す。"""
    import ast

    exercise_path = Path(__file__)
    source = exercise_path.read_text(encoding="utf-8")

    # コールバック関数 update_dashboard が定義されているか
    has_callback_def = "def update_dashboard(" in source

    # @app.callback デコレータが使われているか
    has_callback_decorator = "@app.callback" in source

    # Output が複数使われているか（4パネル構成の確認）
    output_count = source.count('Output(')
    has_four_outputs = output_count >= 4

    # Input が使われているか
    has_input = 'Input(' in source

    return [
        (
            "コールバック関数 update_dashboard() が定義されている",
            has_callback_def,
            "build_app() 内に def update_dashboard(...): を定義してください",
        ),
        (
            "@app.callback デコレータが存在する",
            has_callback_decorator,
            "@app.callback(...) を update_dashboard() の直前に記述してください",
        ),
        (
            "Output が4つ以上定義されている（4パネル構成）",
            has_four_outputs,
            f"現在の Output 数: {output_count}。kpi-cards / boxplot / trend-line / heatmap の Output が必要です",
        ),
        (
            "Input が定義されている（ドロップダウン連動）",
            has_input,
            "Input('place-type-filter', 'value') をコールバックに追加してください",
        ),
    ]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第12回 演習: ダッシュボード設計")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        if args.check:
            # Dashアプリはサーバーを起動せず、静的チェックのみ実施
            run_checks(build_checks())
            sys.exit(0)
        main()
    except Exception as e:
        explain_error(e)
