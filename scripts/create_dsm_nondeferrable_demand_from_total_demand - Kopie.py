import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\johan\Desktop\LEGO-Pyomo")

from InOutModule.ExcelReader import get_Power_Demand
from InOutModule.ExcelWriter import ExcelWriter

src = Path(r"C:\Users\johan\Desktop\LEGO-Pyomo\data\test_multi_rp\Power_Demand.xlsx")
df = get_Power_Demand(str(src))

# Keep all representative periods in the source workbook.
df2 = df.copy()

# Set non-deferrable demand = 70% of total demand
df2["value"] = df2["value"] * 0.7

out_dir = Path(r"C:\Users\johan\Desktop\LEGO-Pyomo\data\test_multi_rp")
writer = ExcelWriter()
writer.write_Power_DemandNonDeferrable(df2, str(out_dir))

print("Created non-deferrable demand file in:", out_dir / "Power_DemandNonDeferrable.xlsx")
print(df2.head())