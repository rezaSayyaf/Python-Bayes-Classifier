import pandas as pd

df = pd.read_csv("emails.csv")

print("Type of loaded data:", type(df))
print("\nFirst 5 rows of the dataset:\n", df.head())
print("\nDataset information:\n")
df.info()
print("\nData types of each column:\n", df.dtypes)
print("\nMissing values in each column:\n", df.isnull().sum())
print("\nClass distribution:\n", df.iloc[:, 1].value_counts())