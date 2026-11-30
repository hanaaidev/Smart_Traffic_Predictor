import json
import pandas as pd
import plotly.express as px
import streamlit as st
from src.config import ROADS, PROCESSED_DIR, MODEL_DIR
from src.train import train
from src.predict import latest_prediction
from src.llm import explain

st.set_page_config(page_title="سامانه هوشمند ترافیک شیراز", page_icon="🚦", layout="wide")
st.title("🚦 سامانه هوشمند پیش‌بینی ترافیک – سناریوی شیراز")
st.caption("پروژه دانشگاهی: پیش‌بینی سری زمانی با XGBoost، داشبورد Streamlit و دستیار زبانی")
st.warning(
    "محدودیت داده: فایل ورودی شمارش ساعتی خودرو در تقاطع‌های ناشناس است. "
    "نام خیابان‌های شیراز فقط برچسب سناریویی است؛ داده‌ها ترافیک واقعی یا زنده شیراز نیستند."
)

if not (MODEL_DIR / "traffic_xgboost_1h.joblib").exists():
    st.info("مدل‌ها هنوز آموزش داده نشده‌اند. برای آموزش، دکمه زیر را بزنید.")
    if st.button("آماده‌سازی داده و آموزش سه مدل", type="primary"):
        with st.spinner("در حال آموزش مدل‌ها و محاسبه معیارهای آزمون..."):
            metrics = train()
        st.success("آموزش و ارزیابی با موفقیت انجام شد.")
        st.json(metrics)
        st.rerun()
    st.stop()

df = pd.read_csv(PROCESSED_DIR / "shiraz_simulated_traffic.csv", parse_dates=["timestamp"])
metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
m1 = metrics["1"]
c1, c2, c3 = st.columns(3)
c1.metric("تعداد رکوردها", f"{len(df):,}")
c2.metric("MAE مدل – افق ۱ ساعت", f"{m1['MAE']:.2f}")
c3.metric("MAE خط مبنای ساده", f"{m1['baseline_last_value_MAE']:.2f}")
st.caption("MAE کمتر بهتر است. مقایسه با خط مبنا نشان می‌دهد مدل از پیش‌بینی ساده آخرین مقدار بهتر عمل کرده است؛ این ارزیابی فقط روی همین دیتاست است.")

st.subheader("ارزیابی مدل‌ها")
metric_rows = []
for h in ("1", "3", "6"):
    m = metrics[h]
    metric_rows.append({
        "افق پیش‌بینی": f"{h} ساعت",
        "MAE مدل": round(m["MAE"], 2),
        "RMSE مدل": round(m["RMSE"], 2),
        "MAE خط مبنا": round(m["baseline_last_value_MAE"], 2),
        "تعداد نمونه آزمون": m["test_rows"]
    })
st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

st.subheader("پیش‌بینی سناریویی")
road = st.selectbox("محور سناریویی", ROADS)
horizon = st.selectbox("افق پیش‌بینی", [1, 3, 6], format_func=lambda n: f"{n} ساعت آینده")
value, forecast_time, current = latest_prediction(road, horizon)
level = "کم" if value < 30 else ("متوسط" if value < 65 else "زیاد")
a, b = st.columns(2)
a.metric("شاخص نسبی پیش‌بینی‌شده", f"{value:.1f} از ۱۰۰", level)
b.metric("آخرین شاخص مشاهده‌شده در دیتاست", f"{current:.1f} از ۱۰۰")
st.caption(f"زمان هدف پیش‌بینی: {forecast_time}. این زمان بر اساس آخرین رکورد دیتاست تاریخی محاسبه شده، نه زمان فعلی.")

st.subheader("روند تاریخی داده")
plot = df[df.road == road].tail(500)
fig = px.line(plot, x="timestamp", y="congestion_index", title=road)
fig.update_yaxes(range=[0, 100], title="شاخص نسبی ازدحام (۰ تا ۱۰۰)")
fig.update_xaxes(title="زمان ثبت در دیتاست")
st.plotly_chart(fig, use_container_width=True)

st.subheader("دستیار زبانی")
st.caption("برای پاسخ‌گویی با LLM بیرونی، باید مشخصات یک API سازگار را در فایل .env وارد کنید. بدون آن، توضیح‌گر محلی فعال است.")
question = st.text_input("سؤال خود را بنویسید", "این پیش‌بینی چه معنایی دارد؟")
if st.button("دریافت توضیح"):
    with st.spinner("در حال آماده‌سازی پاسخ..."):
        st.write(explain(question, road, value, forecast_time))
