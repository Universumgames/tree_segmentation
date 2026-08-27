import pandas as pd
import matplotlib.pyplot as plt

from tile_processor.config import PipelinePaths

# Load CSV
df = pd.read_csv(PipelinePaths().dop_metadata_csv, skiprows=5, delimiter=';')

# Convert "Aktualitaet" column to datetime
df["Aktualitaet"] = pd.to_datetime(df["Aktualitaet"], format="%Y-%m-%d")

# Extract month-day (ignore year)
df["month_day"] = df["Aktualitaet"].dt.strftime("%m-%d")

# Count occurrences
counts = df["month_day"].value_counts()

# Create full calendar range (non-leap year)
full_days = pd.date_range("2001-01-01", "2001-12-31").strftime("%m-%d")

# Reindex to include missing days (fill with 0)
counts = counts.reindex(full_days, fill_value=0)

# Plot as bar chart
plt.figure(figsize=(20, 6))
plt.bar(counts.index, counts.values)

plt.title("Occurrences by Day of Year (All Years Combined)")
plt.xlabel("Month-Day")
plt.ylabel("Occurrences")

# Reduce label clutter (show every 10th label)
plt.xticks(counts.index[::28], rotation=90, fontsize=8)

plt.tight_layout()
plt.show()