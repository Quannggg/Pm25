import os, requests, joblib, numpy as np, pandas as pd

SENSOR_ID = 13502154
today = pd.Timestamp.now(tz="Asia/Ho_Chi_Minh").tz_localize(None).normalize() - pd.Timedelta(days=1)
tomorrow = today + pd.Timedelta(days=1)

def daily_weather(w):
    rad = np.radians(w.wind_direction_10m)
    w["wind_u"] = -w.wind_speed_10m * np.sin(rad)
    w["wind_v"] = -w.wind_speed_10m * np.cos(rad)
    w = w.drop(columns="wind_direction_10m")
    d = w.resample("D").mean()
    d["precipitation"] = w.precipitation.resample("D").sum(min_count=18)
    return d

# 1. PM2.5 của 7 ngày gần nhất
r = requests.get(f"https://api.openaq.org/v3/sensors/{SENSOR_ID}/hours",
    headers={"X-API-Key": os.environ["OPENAQ_API_KEY"]}, timeout=60,
    params={"datetime_from": f"{(today - pd.Timedelta(days=6)).date()}T00:00:00+07:00",
            "limit": 1000})
r.raise_for_status()
pm = pd.Series({pd.Timestamp(d["period"]["datetimeFrom"]["local"][:19]): d["value"]
                for d in r.json()["results"]}, dtype=float)
pm = pm[(pm >= 0) & (pm < 1000)].sort_index()
g = pm.resample("D")
days = pd.date_range(today - pd.Timedelta(days=6), today)
daily = g.mean().where(g.count() >= 18).reindex(days)
if pd.isna(daily[today]):
    print("Số giờ có dữ liệu mỗi ngày:\n", g.count())
    print("Bản ghi mới nhất:", pm.index.max())
    raise SystemExit("Hôm nay chưa đủ 18 giờ dữ liệu, không dự báo.")

# 2. Thời tiết hôm nay và ngày mai
names = ["temperature_2m", "relative_humidity_2m", "precipitation",
         "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=60, params={
    "latitude": 21.0285, "longitude": 105.8542, "hourly": ",".join(names),
    # "forecast_days": 2,
    "past_days": 1, "forecast_days": 1, 
    "timezone": "Asia/Bangkok"})
r.raise_for_status()
w = pd.DataFrame(r.json()["hourly"])
w["time"] = pd.to_datetime(w.time)
w = daily_weather(w.set_index("time").astype(float))

# 3. Tạo đặc trưng giống lúc huấn luyện
row = {"pm25": daily[today]}
row.update(w.loc[today])
for k in [1, 2, 6]:
    row[f"pm25_lag{k}"] = daily.shift(k)[today]
for n in [3, 7]:
    row[f"pm25_mean{n}"] = daily.tail(n).mean()
row["sin"] = np.sin(2 * np.pi * tomorrow.day_of_year / 365.25)
row["cos"] = np.cos(2 * np.pi * tomorrow.day_of_year / 365.25)
row.update(w.loc[tomorrow].add_prefix("fc_"))

# 4. Dự báo và lưu lại
model = joblib.load("model_fc.joblib")
X = pd.DataFrame([row])[list(model.feature_names_in_)]
pred = X.pm25.iloc[0] + model.predict(X)[0]
print(f"PM2.5 dự báo ngày {tomorrow.date()}: {pred:.1f} µg/m³")

rec = pd.DataFrame([{"date": str(tomorrow.date()), "pred": round(pred, 1),
                     "baseline": round(daily[today], 1)}])
if os.path.exists("predictions.csv"):
    rec = pd.concat([pd.read_csv("predictions.csv"), rec])
rec.drop_duplicates("date", keep="first").to_csv("predictions.csv", index=False)

log = pd.read_csv("predictions.csv")
actual = {str(d.date()): round(v, 1) for d, v in daily.dropna().items()}
old = log["actual"] if "actual" in log else pd.Series(np.nan, index=log.index)
log["actual"] = log.date.map(actual).combine_first(old)
log.to_csv("predictions.csv", index=False)