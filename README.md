# Dự báo PM2.5 Hà Nội (ngày tiếp theo)

## Dữ liệu
PM2.5 từ OpenAQ (một trạm) và thời tiết từ Open-Meteo, gộp theo ngày.

## Phương pháp
Random Forest dự đoán mức thay đổi PM2.5 so với hôm nay.
Đánh giá bằng TimeSeriesSplit (4 fold) và 180 ngày cuối.

## Kết quả (MAE, µg/m³)
| | CV | Test |
|---|---|---|
| Baseline | 14.88 | 7.85 |
| Random Forest (thay đổi) | 13.97 | 7.04 |

## Hạn chế
Một trạm, chỉ một mùa đông trọn vẹn, nhiều ngày thiếu dữ liệu.
Tập test đã được xem khi phát triển. Chưa dự báo trực tiếp.

## Cách chạy
python download.py && python merge.py && python train.py
streamlit run app.py