import pandas as pd, matplotlib.pyplot as plt

df = pd.read_csv("daily.csv", index_col=0, parse_dates=True)

fig, ax = plt.subplots(2, 2, figsize=(14, 9))

df.pm25.groupby(df.index.month).median().plot.bar(
    ax=ax[0, 0], title="Trung vị PM2.5 theo tháng")

df.pm25.groupby(df.index.dayofweek).median().plot.bar(
    ax=ax[0, 1], title="Theo thứ (0 = Thứ Hai)")

ax[1, 0].scatter(df.wind_speed_10m, df.pm25, s=10)
ax[1, 0].set_title("Gió và PM2.5")

ax[1, 1].scatter(df.pm25.shift(1), df.pm25, s=10)
ax[1, 1].set_title("Hôm qua và hôm nay")

plt.tight_layout()
plt.savefig("eda.png", dpi=150)
plt.show()

# Tương quan trong từng tháng, để giảm ảnh hưởng của mùa
anom = df - df.groupby(df.index.to_period("M")).transform("mean")
print(anom.corr().pm25.sort_values())

print("Tự tương quan 1 ngày:", df.pm25.corr(df.pm25.shift(1)))