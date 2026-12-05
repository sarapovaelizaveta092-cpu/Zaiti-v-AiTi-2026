"""Convert the source XLSX (4 header rows: blank, 'Параметр N', full name, CODE, unit) to CSV.

Output columns: dt + channel codes (N2, T1, Fc2, ...), the format all v5/v6/service code reads.
python tools/xlsx_to_csv.py "Обучающая выборка.xlsx" data/normal.csv.gz
"""
import sys
import openpyxl
import pandas as pd


def convert(src, dst):
    ws = openpyxl.load_workbook(src, read_only=True, data_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = None
    for row in rows:
        # The code row is the one whose first cell is empty and next cells are short codes.
        if row and row[0] is None and row[1] and str(row[1]).strip() in ("N2", "N1", "T1", "Fc2"):
            header = ["dt"]+[str(c).strip() if c is not None else f"col{i}" for i, c in enumerate(row[1:], 1)]
            next(rows)  # units row
            break
    if header is None:
        raise ValueError("Code header row (N2, N1, ...) not found")
    data = [r[:len(header)] for r in rows if r and r[0] is not None]
    frame = pd.DataFrame(data, columns=header)
    frame["dt"] = pd.to_datetime(frame.dt, dayfirst=True, format="mixed")
    frame = frame.sort_values("dt").drop_duplicates("dt")
    frame.to_csv(dst, index=False, date_format="%d.%m.%Y %H:%M:%S")  # read_data() parses dayfirst=True
    return frame


if __name__ == "__main__":
    f = convert(sys.argv[1], sys.argv[2])
    print(sys.argv[2], f.shape, f.dt.min(), "->", f.dt.max())
