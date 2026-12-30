import joblib, pandas as pd, streamlit as st
import os
# df = pd.read_csv("features.csv", index_col=0, parse_dates=True)
# model = joblib.load("model.joblib")
df = pd.read_csv("features_fc.csv", index_col=0, parse_dates=True)
model = joblib.load("model_fc.joblib")
X = df.drop(columns="target")

cut = df.index.max() - pd.Timedelta(days=180)
test = df[df.index >= cut]

st.title("Dự báo PM2.5 Hà Nội")
chart = pd.DataFrame({"Thực tế": test.target,
                      "Dự báo": X.loc[test.index].pm25 + model.predict(X.loc[test.index])},
                     index=test.index + pd.Timedelta(days=1))
st.line_chart(chart.asfreq("D"))
st.caption("Đánh giá trên 180 ngày cuối")


if os.path.exists("predictions.csv"):
    log = pd.read_csv("predictions.csv")
    last = log.iloc[-1]
    st.metric(f"Dự báo ngày {last.date} (µg/m³)", last.pred)
    st.subheader("Nhật ký dự báo")
    st.dataframe(log.tail(30))