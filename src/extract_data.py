import pandas as pd
import os

DATA_DIR = '../data'

columns = []
data_lines = []
in_data = False

with open(os.path.join(DATA_DIR,"seismic-bumps.arff"), "r", encoding="utf-8") as f:
    for line in f:
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        if in_data:
            data_lines.append(stripped.split(","))
        elif stripped.lower().startswith("@attribute"):
            col_name = stripped.split()[1].strip("'\"")
            columns.append(col_name)
        elif stripped.lower() == "@data":
            in_data = True

df = pd.DataFrame(data_lines, columns=columns)

# Optional: save purely as CSV without the ARFF header
df.to_csv(os.path.join(DATA_DIR,"seismic-bumps.csv"), index=False)
