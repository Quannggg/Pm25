import os, time, requests, pandas as pd

SENSOR_ID = 13502154
H = {"X-API-Key": os.environ["OPENAQ_API_KEY"]}
url = f"https://api.openaq.org/v3/sensors/{SENSOR_ID}/hours"

rows, page = [], 1
while True:
    r = requests.get(url, headers=H, timeout=60,
                     params={"limit": 1000, "page": page})
    if r.status_code == 429:      # gọi quá nhanh
        time.sleep(60)
        continue
    r.raise_for_status()
    data = r.json()["results"]
    rows += [{"time": d["period"]["datetimeFrom"]["local"],
              "pm25": d["value"]} for d in data]
    if len(data) < 1000:
        break
    page += 1
    time.sleep(1)

df = pd.DataFrame(rows)
df.to_csv("pm25_raw.csv", index=False)
print(df.shape, df.time.min(), df.time.max())
print(df.pm25.describe())