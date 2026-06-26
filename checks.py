import pandas as pd
from load_data import open_inv
master=pd.read_excel("output/master_table.xlsx")
dupes=(master.duplicated(subset=["company_code","fiscal_year_open","document_number","item"]).sum())
print("duplicates: ",dupes)
print(master["amount_open"].describe())
print("nagative:",(master["amount_open"]<0).sum())
print(master["due_date"].isna().sum())
print(master["overdue_days"].describe())
print("Open total:",open_inv["amount"].sum())
print("Master total:",master["amount_open"].sum())