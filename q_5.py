import pandas as pd

# بارگذاری داده‌ها از فایل CSV
df = pd.read_csv("emails.csv")

# ستون دوم شامل برچسب کلاس (spam یا not spam) است
# شمارش تعداد ایمیل‌ها در هر کلاس
class_counts = df.iloc[:, 1].value_counts()

# محاسبه احتمال هر کلاس (P(wi))
total_emails = len(df)
class_probs = class_counts / total_emails

# نمایش نتایج
print("Class counts:\n", class_counts)   # تعداد ایمیل‌ها در هر کلاس
print("\nClass probabilities (P(wi)):\n", class_probs)   # احتمال هر کلاس
