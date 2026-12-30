import requests, numpy as np, pandas as pd

# PM2.5: giờ -> ngày
pm = pd.read_csv("pm25_raw.csv")
pm["time"] = pd.to_datetime(pm.time.str[:19])   # giữ giờ Việt Nam
pm = pm[(pm.pm25 >= 0) & (pm.pm25 < 1000)].drop_duplicates("time")
g = pm.set_index("time").pm25.resample("D")
daily = g.mean().where(g.count() >= 18).to_frame("pm25")  # đủ 18/24 giờ

# Thời tiết
r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params={
    "latitude": 21.0285, "longitude": 105.8542,
    "start_date": str(daily.index.min().date()),
    "end_date": str(daily.index.max().date() - pd.Timedelta(days=1)),
    "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
              "surface_pressure,wind_speed_10m,wind_direction_10m",
    "timezone": "Asia/Bangkok"})
r.raise_for_status()
w = pd.DataFrame(r.json()["hourly"])
w["time"] = pd.to_datetime(w.time)
w = w.set_index("time")

# Hướng gió là góc, nên đổi sang 2 thành phần trước khi lấy trung bình
rad = np.radians(w.wind_direction_10m)
w["wind_u"] = -w.wind_speed_10m * np.sin(rad)
w["wind_v"] = -w.wind_speed_10m * np.cos(rad)

weather = w.resample("D").agg({
    "temperature_2m": "mean", "relative_humidity_2m": "mean",
    "precipitation": "sum", "surface_pressure": "mean",
    "wind_speed_10m": "mean", "wind_u": "mean", "wind_v": "mean"})

df = daily.join(weather)
df.to_csv("daily.csv")
print(df.isna().sum())
print(df.corr().pm25.sort_values())