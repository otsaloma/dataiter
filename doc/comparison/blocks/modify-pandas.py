data.assign(c=(data["a"] + data["b"]))
data.assign(c=lambda x: x["a"] + x["b"])
data.assign(c=pd.col("a") + pd.col("b"))
