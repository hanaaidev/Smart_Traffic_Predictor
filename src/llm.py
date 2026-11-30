"""Optional OpenAI-compatible LLM explainer with a safe local fallback."""
import os
import requests
from dotenv import load_dotenv

load_dotenv()

def explain(question, road, predicted_index, timestamp):
    base = os.getenv("LLM_BASE_URL", "").strip()
    key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    context = (
        f"محور سناریویی: {road}\n"
        f"شاخص نسبی پیش‌بینی‌شده: {predicted_index:.1f} از ۱۰۰\n"
        f"زمان پیش‌بینی: {timestamp}\n"
        "این داده‌ها سناریوی شبیه‌سازی‌شده بر اساس شمارش خودرو در تقاطع‌های ناشناس هستند، "
        "نه داده زنده یا اندازه‌گیری‌شده ترافیک شیراز."
    )
    if base and key and model:
        try:
            response = requests.post(
                base.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model, "messages": [
                    {"role": "system", "content": (
                        "تو دستیار فارسی تحلیل داده ترافیک هستی. فقط بر اساس اطلاعات داده‌شده پاسخ بده. "
                        "هرگز داده شبیه‌سازی‌شده را ترافیک زنده شیراز معرفی نکن."
                    )},
                    {"role": "user", "content": context + "\nسؤال کاربر: " + question}
                ], "temperature": 0.3},
                timeout=30
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]
        except Exception as exc:
            return (
                f"اتصال به سرویس زبانی برقرار نشد ({type(exc).__name__}). "
                "توضیح محلی نمایش داده می‌شود.\n" + _local_answer(predicted_index, timestamp)
            )
    return _local_answer(predicted_index, timestamp)

def _local_answer(value, timestamp):
    level = "کم" if value < 30 else ("متوسط" if value < 65 else "زیاد")
    return (
        f"شاخص نسبی پیش‌بینی‌شده برای زمان {timestamp} برابر {value:.1f} از ۱۰۰ است؛ "
        f"در این سناریو سطح ازدحام «{level}» ارزیابی می‌شود. "
        "این خروجی پیش‌بینی مدل بر پایه داده تاریخی بارگذاری‌شده است و وضعیت زنده خیابان را نشان نمی‌دهد."
    )
