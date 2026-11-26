import pandas as pd

df = pd.read_csv("Telco-Customer-Churn.csv")

# print(df.head())
# print(df.shape)
# print(df.info())
# print(df.describe())
# print(df.isnull().sum())

# for column in df.columns:
#     print(column, df[column].unique())

churn_count = df["Churn"].value_counts()
# print(churn_count)

percentage_churn = df["Churn"].value_counts(normalize=True) * 100
# print(percentage_churn)

