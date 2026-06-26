import pandas as pd
master=pd.read_excel("output/master_table.xlsx")
doc=90002209
rows=master[master["document_number"]==doc]
print(rows.T)