import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from lightgbm import LGBMRegressor

df = pd.read_csv("daily.csv", index_col=0, parse_dates=True).asfreq("D")

X = df.copy()   # PM2.5 và thời tiết của hôm nay
for k in [1, 2, 6]:
    X[f"pm25_lag{k}"] = df.pm25.shift(k)
for n in [3, 7]:
    X[f"pm25_mean{n}"] = df.pm25.rolling(n, min_periods=2).mean()
doy = (df.index + pd.Timedelta(days=1)).day_of_year
X["sin"] = np.sin(2 * np.pi * doy / 365.25)
X["cos"] = np.cos(2 * np.pi * doy / 365.25)

y = df.pm25.shift(-1)          # mục tiêu: PM2.5 ngày mai
keep = y.notna() & df.pm25.notna()
X, y = X[keep], y[keep]

cut = X.index.max() - pd.Timedelta(days=180)
tr, te = X.index < cut, X.index >= cut

models = {
    "Ridge": make_pipeline(SimpleImputer(), Ridge(alpha=1.0)),
    "RandomForest": make_pipeline(SimpleImputer(),
        RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42)),
    "LightGBM": LGBMRegressor(n_estimators=200, learning_rate=0.03,
        num_leaves=15, random_state=42, verbose=-1),
}

def report(name, pred, cv=np.nan):
    print(f"{name:13s} CV_MAE={cv:6.2f}  "
          f"test_MAE={mean_absolute_error(y[te], pred):6.2f}  "
          f"test_RMSE={root_mean_squared_error(y[te], pred):6.2f}")

report("Baseline", X.pm25[te])
for name, m in models.items():
    cv = -cross_val_score(m, X[tr], y[tr], cv=TimeSeriesSplit(4),
                          scoring="neg_mean_absolute_error").mean()
    m.fit(X[tr], y[tr])
    report(name, m.predict(X[te]), cv)
    
maes = [mean_absolute_error(y[tr].iloc[v], X[tr].pm25.iloc[v])
        for _, v in TimeSeriesSplit(4).split(X[tr])]
print("Baseline CV_MAE:", np.mean(maes))

rf = models["RandomForest"]
res = pd.DataFrame({"model": (y[te] - rf.predict(X[te])).abs(),
                    "baseline": (y[te] - X.pm25[te]).abs()})
print(res.groupby(res.index.month).agg(["mean", "count"]))

imp = pd.Series(rf[-1].feature_importances_, index=X.columns)
print(imp.sort_values(ascending=False).head(8))

import joblib
joblib.dump(rf, "model.joblib")
X.assign(target=y).to_csv("features.csv")

from sklearn.base import clone

maes = []
for i, v in TimeSeriesSplit(4).split(X[tr]):
    Xa, Xv = X[tr].iloc[i], X[tr].iloc[v]
    m = clone(models["RandomForest"]).fit(Xa, y[tr].iloc[i] - Xa.pm25)
    pred = Xv.pm25 + m.predict(Xv)
    maes.append(mean_absolute_error(y[tr].iloc[v], pred))
print("RF dự đoán thay đổi, CV_MAE:", np.mean(maes))

for k, (i, v) in enumerate(TimeSeriesSplit(4).split(X[tr]), 1):
    Xa, Xv = X[tr].iloc[i], X[tr].iloc[v]
    m = clone(models["RandomForest"]).fit(Xa, y[tr].iloc[i] - Xa.pm25)
    print("Fold", k,
          "model", round(mean_absolute_error(y[tr].iloc[v], Xv.pm25 + m.predict(Xv)), 2),
          "baseline", round(mean_absolute_error(y[tr].iloc[v], Xv.pm25), 2))

delta = clone(models["RandomForest"]).fit(X[tr], y[tr] - X[tr].pm25)
report("RF_delta", X[te].pm25 + delta.predict(X[te]), np.mean(maes))
joblib.dump(delta, "model.joblib")