
import os
import pandas as pd

# Main project dataset folder
base_path = r"C:\data_science\project\financial_resilience_intelligence\datasets\raw"

print("\nHCES DATASET INSPECTION")
print("=" * 60)

# Check whether the main folder exists
if not os.path.exists(base_path):
    print("ERROR: Dataset folder does not exist!")
    print("Expected location:", base_path)
    raise SystemExit

# Search for CSV files in all subfolders
csv_files = []

for root, dirs, files in os.walk(base_path):
    for file in files:
        if file.lower().endswith(".csv"):
            csv_files.append(os.path.join(root, file))

if not csv_files:
    print("No CSV files found!")
    print("Please extract the ZIP file into:", base_path)
    raise SystemExit

print("Total CSV files found:", len(csv_files))

# Inspect each CSV file
for file_path in csv_files:

    print("\n" + "=" * 60)
    print("FILE:", os.path.basename(file_path))
    print("LOCATION:", file_path)

    try:
        df = pd.read_csv(file_path, nrows=5, encoding="utf-8")

        print("NUMBER OF COLUMNS:", len(df.columns))
        print("COLUMN NAMES:")

        for column in df.columns:
            print("-", column)

        print("\nFIRST 5 ROWS:")
        print(df.head().to_string(index=False))

    except UnicodeDecodeError:
        try:
            df = pd.read_csv(file_path, nrows=5, encoding="latin-1")
            print("COLUMN NAMES:", list(df.columns))
            print(df.head().to_string(index=False))

        except Exception as e:
            print("Could not read file:", e)

    except Exception as e:
        print("ERROR:", e)

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED!")
