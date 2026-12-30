import numpy as np, pandas as pd, requests
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error

df = pd.read_csv("features.csv", index_col=0, parse_dates=True)

# 1. Tải dự báo thời tiết
names = ["temperature_2m", "relative_humidity_2m", "precipitation",
         "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast",
    timeout=120, params={
        "latitude": 21.0285, "longitude": 105.8542,
        "start_date": str(df.index.min().date()),
        "end_date": str((df.index.max() + pd.Timedelta(days=1)).date()),
        "hourly": ",".join(f"{n}_previous_day1" for n in names),
        "timezone": "Asia/Bangkok"})
r.raise_for_status()
w = pd.DataFrame(r.json()["hourly"])
w["time"] = pd.to_datetime(w.time)
w = w.set_index("time").astype(float)
w.columns = [c.replace("_previous_day1", "") for c in w.columns]

# 2. Gộp theo ngày
rad = np.radians(w.wind_direction_10m)
w["wind_u"] = -w.wind_speed_10m * np.sin(rad)
w["wind_v"] = -w.wind_speed_10m * np.cos(rad)
w = w.drop(columns="wind_direction_10m")
day = w.resample("D").mean()
day["precipitation"] = w.precipitation.resample("D").sum(min_count=18)

# 3. Đưa dự báo của ngày mai về dòng hôm nay
nxt = day.shift(-1).add_prefix("fc_")

X = df.drop(columns="target")
y = df.target
X_new = X.join(nxt)
print("Số ngày thiếu dự báo:\n", X_new.filter(like="fc_").isna().sum())

# 4. So sánh bằng CV, chỉ trên phần train
cut = df.index.max() - pd.Timedelta(days=180)
tr = df.index < cut

def cv(data):
    scores = []
    for i, v in TimeSeriesSplit(4).split(data[tr]):
        Xa, Xv = data[tr].iloc[i], data[tr].iloc[v]
        m = make_pipeline(SimpleImputer(), RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, random_state=42))
        m.fit(Xa, y[tr].iloc[i] - Xa.pm25)
        scores.append(mean_absolute_error(y[tr].iloc[v], Xv.pm25 + m.predict(Xv)))
    return np.round(scores, 2), round(np.mean(scores), 2)

print("Không có dự báo:", cv(X))
print("Có dự báo      :", cv(X_new))

import joblib

model = make_pipeline(SimpleImputer(), RandomForestRegressor(
    n_estimators=300, min_samples_leaf=5, random_state=42))
model.fit(X_new[tr], y[tr] - X_new[tr].pm25)

te = ~tr
pred = X_new[te].pm25 + model.predict(X_new[te])
print("test_MAE:", round(mean_absolute_error(y[te], pred), 2))

joblib.dump(model, "model_fc.joblib")
X_new.assign(target=y).to_csv("features_fc.csv")