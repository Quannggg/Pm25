# Hanoi PM2.5 Next-Day Forecasting

Predicts the daily average PM2.5 concentration in Hanoi for the next day, using air-quality history and weather data.


## Data

- **PM2.5:** hourly measurements from one OpenAQ sensor (ID `13502154`), about 18 months (2025–2026).
- **Weather:** Open-Meteo (Historical Weather, Previous Runs and Forecast APIs).
- Data is aggregated by day. A PM2.5 day is kept only if it has at least 18 hourly values. Missing days are not filled.

## Method

- **Features:** today's PM2.5 and weather, PM2.5 lags and rolling means, day of year (sine/cosine), and next-day weather forecasts.
- **Target:** the change in PM2.5 from today to tomorrow.
- **Model:** Random Forest (300 trees, `min_samples_leaf=5`). Ridge and LightGBM were also compared on the absolute PM2.5 value.
- **Baseline:** persistence (tomorrow equals today).
- **Validation:** 4-fold `TimeSeriesSplit` on the training period, plus the last 180 days as a test set.

## Results

MAE in µg/m³ (lower is better).

| Model | CV MAE | Test MAE |
|---|---|---|
| Persistence baseline | 14.88 | 7.85 |
| Ridge | 18.81 | 7.72 |
| LightGBM | 17.97 | 7.93 |
| Random Forest | 16.82 | 7.11 |
| Random Forest, predicting change | 13.97 | 7.04 |
| **Random Forest, predicting change + weather forecast** | **13.54** | **6.30** |

The final model reduces cross-validation MAE by about **9%** compared with the baseline. The test set was inspected several times during development, so the test figures are likely optimistic.

## Project structure

| File | Purpose |
|---|---|
| `find_stations.py` | Find PM2.5 sensors around Hanoi |
| `download.py` | Download hourly PM2.5 data |
| `merge.py` | Clean the data and merge it with weather |
| `eda.py` | Exploratory data analysis |
| `train.py` | Build features and compare models |
| `forecast_exp.py` | Add weather forecasts and train the final model |
| `predict.py` | Make a live forecast and log it |
| `app.py` | Streamlit dashboard |

## How to run

```bash
pip install -r requirements.txt
pip install lightgbm matplotlib          # needed for training and EDA
export OPENAQ_API_KEY="your_key"

python download.py
python merge.py
python train.py
python forecast_exp.py
python predict.py
streamlit run app.py
```

## Daily forecasting

A GitHub Actions workflow (`.github/workflows/predict.yml`) is set to run `predict.py` every morning at about 08:17 Vietnam time and append the result to `predictions.csv`. Add `OPENAQ_API_KEY` as a repository secret.

With this schedule, the model uses data up to yesterday and forecasts the average for the current day.

## Limitations

- Only one sensor and one full winter of data.
- Many days are missing.
- Sudden pollution spikes are hard to predict.
- Live weather inputs come from a different API than the training data, so they may differ slightly.
- Live performance has not been evaluated yet.

## Future work

- Score the logged forecasts after several weeks.
- Collect more data and add more sensors.
- Add prediction intervals and high-pollution alerts.