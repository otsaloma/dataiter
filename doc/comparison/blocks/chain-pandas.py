(data
 .loc[pd.col("year") == 2021]
 .sort_values("sales", ascending=False)
 .head(10))
