import pandas as pd
master = pd.read_excel("output/master_table.xlsx")
aging = (master.groupby("aging_bucket").agg({
    "amount_open":"sum",
    "document_number":"count"
}).reset_index())
print(aging)