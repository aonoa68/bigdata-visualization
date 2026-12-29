"""
第11回 演習スクリプト
テーマ: インタラクティブな時系列チャートによる探索的データ分析

実行方法:
    python exercise.py
    → output.html が生成される。ブラウザで開いて操作する。

依存ライブラリ:
    pip install plotly pandas numpy

共有データ(shared_data.py)がない場合は、自動でサンプルデータを生成する。
"""

import sys
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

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
    # 講義資料ディレクトリの shared_data.py を探す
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
    shared_data.py が利用できない場合のフォールバック用サンプルデータを生成する。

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
    n_locations = 50

    rows = []
    for loc_id in range(1, n_locations + 1):
        pt = rng.choice(place_types)
        for week in weeks:
            t = weeks.get_loc(week)
            season = np.sin(2 * np.pi * t / 52)
            happiness = np.clip(6.0 + season + rng.normal(0, 0.8), 0, 10)
            stress = np.clip(5.0 - 0.5 * season + rng.normal(0, 0.8), 0, 10)
            sentiment = np.clip((happiness - stress) / 10 + rng.normal(0, 0.05), -1, 1)
            rows.append({
                "location_id": loc_id,
                "place_type": pt,
                "week": week,
                "happiness_score": round(float(happiness), 2),
                "stress_score": round(float(stress), 2),
                "sentiment_score": round(float(sentiment), 3),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 分析ユーティリティ
# ---------------------------------------------------------------------------

def aggregate_weekly_mean(
    df: pd.DataFrame,
    metric: str,
    place_type: str | None = None,
) -> pd.DataFrame:
    """
    週次・場所種別の平均値を集計する。

    Parameters
    ----------
    df : pd.DataFrame
        元データ
    metric : str
        集計対象の列名（例: "happiness_score"）
    place_type : str | None
        フィルタする場所種別。None の場合は全地点を集計。

    Returns
    -------
    pd.DataFrame
        week, mean, std の列を持つ DataFrame
    """
    if place_type is not None:
        df = df[df["place_type"] == place_type]
    agg = (
        df.groupby("week")[metric]
        .agg(mean="mean", std="std")
        .reset_index()
    )
    agg["std"] = agg["std"].fillna(0)
    return agg


def detect_anomalies(series_mean: pd.Series, series_std: pd.Series, sigma: float = 2.0) -> pd.Series:
    """
    平均 ± sigma×標準偏差 を外れた点を異常値とみなすマスクを返す。

    Parameters
    ----------
    series_mean : pd.Series
        週次平均値の系列
    series_std : pd.Series
        週次標準偏差の系列（この関数では使わない。判定は series_mean 自身の平均と標準偏差で行う）
    sigma : float
        異常値判定のしきい値（デフォルト 2σ）

    Returns
    -------
    pd.Series[bool]
        異常値フラグ（True = 異常値）
    """
    global_mean = series_mean.mean()
    global_std = series_mean.std()
    return (series_mean - global_mean).abs() > sigma * global_std


# ---------------------------------------------------------------------------
# 可視化
# ---------------------------------------------------------------------------

METRIC_LABELS = {
    "happiness_score": "幸福感スコア (0-10)",
    "stress_score": "ストレススコア (0-10)",
    "sentiment_score": "感情極性 (-1 to 1)",
}

PLACE_TYPES = ["全地点", "公園", "駅前", "商業施設", "住宅地", "オフィス街"]
METRICS = ["happiness_score", "stress_score", "sentiment_score"]


def build_time_series_figure(df: pd.DataFrame) -> go.Figure:
    """
    インタラクティブな時系列チャートを構築する。

    機能:
    - ドロップダウンで場所種別フィルタリング
    - 範囲選択スライダー (rangeselector + rangeslider)
    - 異常値（平均±2σ）をマーカーで強調
    - 複数指標の切り替え（happiness / stress / sentiment）

    Parameters
    ----------
    df : pd.DataFrame
        都市空間×感情データ

    Returns
    -------
    go.Figure
        Plotlyフィギュアオブジェクト
    """
    fig = go.Figure()

    # 全トレースを事前に生成し、ボタンで表示/非表示を切り替える
    # トレースの構成: (metric, place_type) の組み合わせ
    trace_index = 0
    trace_map = {}  # (metric, place_type) -> [trace_indices]

    for metric in METRICS:
        for pt_label in PLACE_TYPES:
            pt_filter = None if pt_label == "全地点" else pt_label
            agg = aggregate_weekly_mean(df, metric, pt_filter)
            anomaly_mask = detect_anomalies(agg["mean"], agg["std"])

            # メイントレース（折れ線）
            fig.add_trace(go.Scatter(
                x=agg["week"],
                y=agg["mean"],
                mode="lines",
                name=f"{pt_label} - {METRIC_LABELS[metric]}",
                line=dict(width=2),
                visible=False,
            ))
            main_idx = trace_index
            trace_index += 1

            # 信頼帯（±2σ）
            if agg["std"].sum() > 0:
                # 全体σを使って帯を描画
                global_std = agg["mean"].std()
                global_mean = agg["mean"].mean()
                upper = agg["mean"].copy()
                lower = agg["mean"].copy()
                upper[:] = global_mean + 2 * global_std
                lower[:] = global_mean - 2 * global_std

                fig.add_trace(go.Scatter(
                    x=pd.concat([agg["week"], agg["week"][::-1]]),
                    y=pd.concat([upper, lower[::-1]]),
                    fill="toself",
                    fillcolor="rgba(100, 149, 237, 0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=f"±2σ帯 ({pt_label})",
                    showlegend=False,
                    visible=False,
                    hoverinfo="skip",
                ))
                band_idx = trace_index
                trace_index += 1
            else:
                band_idx = None

            # 異常値マーカー
            anomaly_df = agg[anomaly_mask]
            fig.add_trace(go.Scatter(
                x=anomaly_df["week"],
                y=anomaly_df["mean"],
                mode="markers",
                marker=dict(color="red", size=10, symbol="circle-open", line=dict(width=2)),
                name=f"異常値 ({pt_label})",
                showlegend=True if anomaly_df.shape[0] > 0 else False,
                visible=False,
            ))
            anomaly_idx = trace_index
            trace_index += 1

            trace_map[(metric, pt_label)] = {
                "main": main_idx,
                "band": band_idx,
                "anomaly": anomaly_idx,
            }

    total_traces = trace_index

    def make_visibility(selected_metric: str, selected_pt: str) -> list[bool]:
        """指定した metric と place_type のトレースのみ True にした visibility リストを返す。"""
        vis = [False] * total_traces
        indices = trace_map[(selected_metric, selected_pt)]
        vis[indices["main"]] = True
        if indices["band"] is not None:
            vis[indices["band"]] = True
        vis[indices["anomaly"]] = True
        return vis

    # デフォルト表示: happiness_score × 全地点
    default_vis = make_visibility("happiness_score", "全地点")
    for i, v in enumerate(default_vis):
        fig.data[i].visible = v

    # --- ドロップダウン: 場所種別 ---
    place_buttons = []
    for pt_label in PLACE_TYPES:
        # 現在アクティブな metric を happiness_score として固定（metric ボタンと独立）
        # 実際の講義では「ボタン組み合わせ」を演習問題として問う
        place_buttons.append(dict(
            label=pt_label,
            method="update",
            args=[
                {"visible": make_visibility("happiness_score", pt_label)},
                {"title": f"週次感情スコア推移 | {pt_label} | 幸福感スコア",
                 "yaxis.title.text": METRIC_LABELS["happiness_score"]},
            ],
        ))

    # --- ドロップダウン: 指標切り替え ---
    metric_buttons = []
    for metric in METRICS:
        metric_buttons.append(dict(
            label=METRIC_LABELS[metric],
            method="update",
            args=[
                {"visible": make_visibility(metric, "全地点")},
                # update の引数は [トレース, レイアウト, トレース番号] の順。
                # y軸タイトルは第3引数ではなく、レイアウトの辞書に入れる。
                {"title": f"週次感情スコア推移 | 全地点 | {METRIC_LABELS[metric]}",
                 "yaxis.title.text": METRIC_LABELS[metric]},
            ],
        ))

    fig.update_layout(
        title="週次感情スコア推移 | 全地点 | 幸福感スコア",
        xaxis_title="週",
        yaxis_title="幸福感スコア (0-10)",
        height=550,
        template="plotly_white",
        legend=dict(x=1.02, y=1, xanchor="left"),
        updatemenus=[
            # ドロップダウン1: 場所種別
            dict(
                buttons=place_buttons,
                direction="down",
                showactive=True,
                x=0.0,
                xanchor="left",
                y=1.15,
                yanchor="top",
                pad={"r": 10, "t": 10},
            ),
            # ドロップダウン2: 指標
            dict(
                buttons=metric_buttons,
                direction="down",
                showactive=True,
                x=0.35,
                xanchor="left",
                y=1.15,
                yanchor="top",
                pad={"r": 10, "t": 10},
            ),
        ],
        annotations=[
            dict(text="場所種別:", x=0.0, xref="paper", y=1.20, yref="paper",
                 align="left", showarrow=False),
            dict(text="指標:", x=0.35, xref="paper", y=1.20, yref="paper",
                 align="left", showarrow=False),
        ],
        # 範囲選択スライダー
        xaxis=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=1, label="1ヶ月", step="month", stepmode="backward"),
                    dict(count=3, label="3ヶ月", step="month", stepmode="backward"),
                    dict(count=6, label="6ヶ月", step="month", stepmode="backward"),
                    dict(step="all", label="全期間"),
                ],
                bgcolor="#f0f0f0",
                activecolor="#4a90d9",
            ),
            rangeslider=dict(visible=True),
            type="date",
        ),
    )

    return fig


# ---------------------------------------------------------------------------
# メイン処理
# ---------------------------------------------------------------------------

def main() -> None:
    """演習スクリプトのエントリーポイント。"""
    print("データを読み込み中...")
    df = load_data()
    print(f"  行数: {len(df)}, 地点数: {df['location_id'].nunique()}, 期間: {df['week'].min().date()} 〜 {df['week'].max().date()}")

    print("インタラクティブチャートを構築中...")
    fig = build_time_series_figure(df)

    output_path = Path(__file__).parent / "output.html"
    fig.write_html(str(output_path))
    print(f"HTMLファイルを保存しました: {output_path}")
    print("ブラウザで output.html を開いて操作してください。")


# ---------------------------------------------------------------------------
# 演習問題
# ---------------------------------------------------------------------------
"""
【演習問題】

Q1. 場所種別「公園」と「オフィス街」のhappiness_scoreを目視で比較し、
    傾向の違いを1〜2文で説明しなさい。
    （ヒント: ドロップダウンで場所種別を切り替えて比較する）

Q2. stress_scoreに切り替えたとき、異常値（赤い丸）が最も多く現れる
    場所種別はどこか。その理由を考察しなさい。

Q3. rangeselectorで「3ヶ月」を選択し、4月〜6月と7月〜9月の
    happiness_scoreの変化を比較しなさい。季節効果はあるか？

Q4. 現在のコードでは「場所種別ドロップダウン」と「指標ドロップダウン」が
    独立して動作している（片方を変えると、もう片方は happiness_score/全地点に
    リセットされる）。両方を連動させるにはどのように改修すればよいか、
    方針を述べなさい。（実装は不要）

Q5. 以下のコードを参考に、sentiment_scoreの時系列を「場所種別ごとに色分けした
    1つのグラフ」に描き直しなさい。px.line() を使うこと。

    # ヒントコード
    import plotly.express as px
    agg = df.groupby(["week", "place_type"])["sentiment_score"].mean().reset_index()
    fig2 = px.line(agg, x="week", y="sentiment_score", color="place_type",
                   title="場所種別別 感情極性の推移")
    fig2.write_html("output_q5.html")
"""

# ---------------------------------------------------------------------------
# ヒント辞書
# ---------------------------------------------------------------------------

HINTS = {
    1: [
        # L1: 方向性
        "ドロップダウンで場所種別を切り替えてグラフを比較してみましょう。\n"
        "「全地点」「公園」「オフィス街」をそれぞれ選択して、mean の折れ線の高さを目視で比べます。",
        # L2: 使うべきAPIや手順
        "1. ドロップダウンメニューで '公園' を選択 → グラフを確認\n"
        "2. 次に 'オフィス街' を選択 → グラフを比較（y 軸の範囲は選択ごとに自動で変わるので、目盛りを確認する）\n"
        "3. 平均値（線の高さ）と週平均の変動幅（±2σ帯の幅）に着目して差異を読み取る",
        # L3: コードの断片
        "# 数値で確認したい場合は以下を実行\n"
        "import pandas as pd\n"
        "df = load_data()\n"
        "for pt in ['公園', 'オフィス街']:\n"
        "    agg = aggregate_weekly_mean(df, 'happiness_score', pt)\n"
        "    print(f'{pt}: mean={agg[\"mean\"].mean():.2f}, std={agg[\"mean\"].std():.2f}')",
    ],
    2: [
        # L1: 方向性
        "指標ドロップダウンを 'ストレススコア' に切り替えたあと、\n"
        "場所種別ドロップダウンを順番に切り替えて赤いマーカーの数を数えましょう。",
        # L2: 使うべきAPIや手順
        "detect_anomalies() は平均±2σ外れをフラグとして返します。\n"
        "外れる週は各系列で0〜1週程度なので、「最も多い」と言い切れるかも考えましょう。\n"
        "anomaly_mask が True になった点が赤丸になります。\n"
        "各場所種別について agg[anomaly_mask].shape[0] で個数を確認できます。",
        # L3: コードの断片
        "df = load_data()\n"
        "for pt in ['公園', '駅前', '商業施設', '住宅地', 'オフィス街']:\n"
        "    agg = aggregate_weekly_mean(df, 'stress_score', pt)\n"
        "    mask = detect_anomalies(agg['mean'], agg['std'])\n"
        "    print(f'{pt}: 異常値数 = {mask.sum()}')",
    ],
    3: [
        # L1: 方向性
        "rangeselector の '3ヶ月' ボタンをクリックし、\n"
        "rangeslider を左右にドラッグして4〜6月と7〜9月をそれぞれ表示してみましょう。",
        # L2: 使うべきAPIや手順
        "rangeselector は xaxis 内の buttons で定義されています。\n"
        "step='month' / count=3 / stepmode='backward' の設定を確認し、\n"
        "rangeslider でウィンドウを移動させると任意の3ヶ月区間を表示できます。",
        # L3: コードの断片
        "# コードで期間ごとの平均を比較する場合\n"
        "df = load_data()\n"
        "agg = aggregate_weekly_mean(df, 'happiness_score')\n"
        "q1 = agg[(agg['week'] >= '2024-04-01') & (agg['week'] < '2024-07-01')]['mean'].mean()\n"
        "q2 = agg[(agg['week'] >= '2024-07-01') & (agg['week'] < '2024-10-01')]['mean'].mean()\n"
        "print(f'4〜6月平均: {q1:.3f}  /  7〜9月平均: {q2:.3f}')",
    ],
    4: [
        # L1: 方向性
        "現在の2つのドロップダウンは互いに独立しているため、\n"
        "片方を変えると残りの選択がリセットされます。\n"
        "どのようなデータ構造にすれば両方の状態を保持できるかを考えましょう。",
        # L2: 使うべきAPIや手順
        "update_layout() の updatemenus 内の各ボタンは args に visibility リストを渡しています。\n"
        "両軸を連動させるには、(metric, place_type) の全組み合わせに対して\n"
        "make_visibility(metric, pt) を呼ぶ2重ループでボタンを生成し、\n"
        "HTML だけで行う場合、片方の選択状態を覚えておく仕組みがないため、Dash などコールバックのある仕組みを使う方法もあります。",
        # L3: コードの断片
        "# 全組み合わせのボタンを作る例は上の手順のとおり。選択状態を保持するには\n"
        "# Dash + dcc.Dropdown を使えばコールバックで両変数を自然に扱える\n"
        "# from dash import Input, Output\n"
        "# @app.callback(Output('graph','figure'),\n"
        "#               Input('metric-dd','value'), Input('place-dd','value'))\n"
        "# def update(metric, pt): return build_figure(df, metric, pt)",
    ],
    5: [
        # L1: 方向性
        "px.line() に color='place_type' を指定すると場所種別ごとに色分けされた\n"
        "折れ線グラフを1つの figure にまとめることができます。",
        # L2: 使うべきAPIや手順
        "1. df を week × place_type でグループ化して sentiment_score の平均を集計\n"
        "2. px.line(agg, x='week', y='sentiment_score', color='place_type') を呼ぶ\n"
        "3. fig.write_html('output_q5.html') で HTML に保存\n"
        "4. ブラウザで開いて確認する",
        # L3: コードの断片
        "import plotly.express as px\n"
        "df = load_data()\n"
        "agg = df.groupby(['week', 'place_type'])['sentiment_score'].mean().reset_index()\n"
        "fig2 = px.line(\n"
        "    agg, x='week', y='sentiment_score', color='place_type',\n"
        "    title='場所種別別 感情極性の推移',\n"
        "    labels={'sentiment_score': '感情極性 (-1〜1)', 'week': '週', 'place_type': '場所種別'},\n"
        "    template='plotly_white',\n"
        ")\n"
        "fig2.write_html('output_q5.html')\n"
        "print('output_q5.html を保存しました')",
    ],
}


# ---------------------------------------------------------------------------
# 自動チェック
# ---------------------------------------------------------------------------

def build_checks():
    """出力ファイルの存在チェックリストを返す。"""
    output_path = Path(__file__).parent / "output.html"
    return [
        (
            "output.html が生成されている",
            output_path.exists() and output_path.stat().st_size > 0,
            "`python exercise.py` を実行して output.html を生成してください",
        ),
        (
            "output.html のサイズが 10KB 以上ある（正常なHTMLが書き出されている）",
            output_path.exists() and output_path.stat().st_size >= 10_000,
            "output.html が小さすぎます。fig.write_html() が正しく呼ばれているか確認してください",
        ),
    ]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from layer1_helper import make_parser, show_hint, run_checks, explain_error

    parser = make_parser("第11回 演習: インタラクティブ時系列チャート")
    args = parser.parse_args()

    if args.hint:
        show_hint(HINTS, args.hint, level=args.level)
        sys.exit(0)

    try:
        if args.check:
            # チェック前に一度 main() を実行して output.html を生成する
            main()
            run_checks(build_checks())
            sys.exit(0)
        main()
    except Exception as e:
        explain_error(e)
