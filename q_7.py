import pandas as pd
import numpy as np

# بارگذاری فایل احتمال‌های ساخته شده در سوال 6
prob_df = pd.read_csv("word_probabilities.csv", index_col=0)

# اضافه کردن ستون‌های لگاریتم احتمال‌ها
prob_df['log_P(x|spam)'] = np.log(prob_df['P(x|spam)'].replace(0, 1e-10))
prob_df['log_P(x|not spam)'] = np.log(prob_df['P(x|not spam)'].replace(0, 1e-10))

# نمایش نمونه خروجی
print("Probabilities with log values added:\n")
print(prob_df.head())

# ذخیره دوباره در همان فایل
prob_df.to_csv("word_probabilities.csv", index=True)
