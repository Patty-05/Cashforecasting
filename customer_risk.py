import pandas as pd
master = pd.read_excel("output/master_table.xlsx")
risk = (master.groupby("customer_open").agg({
    "amount_open": "sum",
    "document_number" : "count",
    "overdue_days" : "mean"
}).reset_index())
risk=risk.sort_values(by="amount_open",ascending=False)
print(risk.head(20))
risk.to_excel("output/customer_risk.xlsx",index=False)