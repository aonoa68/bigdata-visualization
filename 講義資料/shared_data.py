"""
ビッグデータ応用Ⅰ 共通サンプルデータ生成スクリプト
全講義で使用する「都市空間×感情」の合成データを乱数で生成する（実測データではない）。

データ概要:
  - 50地点 × 24週 (2024年4月〜9月、週次平均) = 1200行
  - 属性: 場所属性(物理), 時間属性, 感情スコア, 利用属性

使い方:
  python shared_data.py          # data/city_emotion.parquet を出力
  from shared_data import load_data; df = load_data()
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_LOCATIONS = 50
N_WEEKS = 24  # 6ヶ月


PLACE_TYPES = {
    "公園": {"noise": 45, "green": 0.7, "crowd": 0.4, "happiness": 7.2, "stress": 3.1},
    "駅前": {"noise": 75, "green": 0.1, "crowd": 0.85, "happiness": 5.8, "stress": 6.5},
    "商業施設": {"noise": 65, "green": 0.05, "crowd": 0.75, "happiness": 6.5, "stress": 5.0},
    "住宅地": {"noise": 40, "green": 0.35, "crowd": 0.2, "happiness": 6.8, "stress": 3.8},
    "オフィス街": {"noise": 60, "green": 0.08, "crowd": 0.6, "happiness": 5.5, "stress": 7.0},
}


def generate_locations(rng: np.random.Generator) -> pd.DataFrame:
    types = list(PLACE_TYPES.keys())
    place_type = rng.choice(types, size=N_LOCATIONS)

    lat_center, lon_center = 43.07, 141.35  # 札幌近辺
    lats = lat_center + rng.normal(0, 0.05, N_LOCATIONS)
    lons = lon_center + rng.normal(0, 0.08, N_LOCATIONS)

    rows = []
    for i, pt in enumerate(place_type):
        base = PLACE_TYPES[pt]
        rows.append(
            {
                "location_id": i + 1,
                "place_type": pt,
                "latitude": round(lats[i], 5),
                "longitude": round(lons[i], 5),
                "green_ratio_base": base["green"],
                "noise_base": base["noise"],
                "crowd_base": base["crowd"],
                "happiness_base": base["happiness"],
                "stress_base": base["stress"],
            }
        )
    return pd.DataFrame(rows)


def generate_timeseries(locations: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    start = pd.Timestamp("2024-04-01")
    weeks = pd.date_range(start, periods=N_WEEKS, freq="W-MON")

    rows = []
    for _, loc in locations.iterrows():
        for t, week in enumerate(weeks):
            # 季節変動（t=0 春、t=12 秋）
            season = np.sin(2 * np.pi * t / 52)
            temp = 12 + 12 * season + rng.normal(0, 2)

            noise = loc["noise_base"] + rng.normal(0, 3)
            green = np.clip(loc["green_ratio_base"] + 0.05 * season + rng.normal(0, 0.03), 0, 1)
            crowd = np.clip(loc["crowd_base"] + 0.1 * season + rng.normal(0, 0.05), 0, 1)
            pm25 = np.clip(12 + 5 * np.cos(2 * np.pi * t / 52) + rng.normal(0, 2), 0, 50)

            # 感情スコア(0-10): 気温・緑・騒音・混雑から生成
            happiness = (
                loc["happiness_base"]
                + 0.05 * (temp - 15)
                + 1.5 * green
                - 0.03 * (noise - 50)
                - 0.5 * crowd
                + rng.normal(0, 0.5)
            )
            stress = (
                loc["stress_base"]
                - 0.8 * green
                + 0.04 * (noise - 50)
                + 0.8 * crowd
                + rng.normal(0, 0.5)
            )
            sentiment = (happiness - stress) / 10 + rng.normal(0, 0.05)

            visit_count = int(np.clip(crowd * 500 + rng.normal(0, 30), 0, None))

            rows.append(
                {
                    "location_id": int(loc["location_id"]),
                    "place_type": loc["place_type"],
                    "latitude": loc["latitude"],
                    "longitude": loc["longitude"],
                    "week": week,
                    "temperature": round(temp, 1),
                    "noise_level": round(noise, 1),
                    "green_ratio": round(float(green), 3),
                    "crowd_density": round(float(crowd), 3),
                    "pm25": round(float(pm25), 1),
                    "happiness_score": round(float(np.clip(happiness, 0, 10)), 2),
                    "stress_score": round(float(np.clip(stress, 0, 10)), 2),
                    "sentiment_score": round(float(np.clip(sentiment, -1, 1)), 3),
                    "visit_count": visit_count,
                }
            )

    return pd.DataFrame(rows)


def build_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    locations = generate_locations(rng)
    df = generate_timeseries(locations, rng)
    return df


def load_data(cache: bool = True) -> pd.DataFrame:
    path = Path(__file__).parent / "data" / "city_emotion.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    df = build_dataset()
    if cache:
        path.parent.mkdir(exist_ok=True)
        df.to_parquet(path, index=False)
    return df


def describe_dataset(df: pd.DataFrame) -> None:
    print(f"行数: {len(df)}, 列数: {len(df.columns)}")
    print(f"期間: {df['week'].min()} 〜 {df['week'].max()}")
    print(f"地点数: {df['location_id'].nunique()}")
    print(f"場所種別: {df['place_type'].value_counts().to_dict()}")
    print("\n基本統計量:")
    cols = ["temperature", "noise_level", "green_ratio", "crowd_density",
            "pm25", "happiness_score", "stress_score", "sentiment_score"]
    print(df[cols].describe().round(2))


if __name__ == "__main__":
    df = load_data(cache=True)
    describe_dataset(df)
    print("\ndata/city_emotion.parquet に保存しました。")
