import pandas as pd, matplotlib.pyplot as plt

df = pd.read_csv("pm25_raw.csv", parse_dates=["time"]).set_index("time")
df = df[(df.pm25 >= 0) & (df.pm25 < 1000)]   # ngưỡng lọc thô
daily = df.pm25.resample("D").mean()
print("Tỷ lệ ngày thiếu:", daily.isna().mean())
daily.plot(figsize=(14, 4), title="PM2.5 trung bình ngày")
plt.show()