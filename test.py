import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd
import seaborn as sns

# 1. Your dataset from the table
data = {
    "decile": [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
    "spy_recall": [78, 86, 92, 98, 98, 100, 100, 100, 100, 100],
    "precision": [65, 36, 26, 21, 16, 14, 12, 10, 9, 8],
}
df = pd.DataFrame(data)

# Convert decile to string so all 10 deciles appear individually in the legend
df["decile"] = df["decile"].astype(str)

# 2. Initialize the plot
plt.figure(figsize=(8, 6))

# 3. Create the scatter plot
ax = sns.scatterplot(
    data=df,
    x="spy_recall",
    y="precision",
    hue="decile",
    palette="tab10",  # 10 distinct colors so Deciles 1–5 are easy to tell apart at 100% recall
    s=130,
    edgecolor="black",
)

# 4. Formatting and Percentage Labels
plt.title("Precision vs. Spy Recall by Decile", fontsize=14, pad=12)
plt.xlabel("Spy Recall", fontsize=12)
plt.ylabel("Precision", fontsize=12)
plt.xlim(74, 103)
plt.ylim(0, 72)

ax.xaxis.set_major_formatter(mtick.PercentFormatter())
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
plt.grid(True, linestyle="--", alpha=0.5)

# 5. Place the legend outside the plot area
plt.legend(title="Deciles", bbox_to_anchor=(1.02, 1), loc="upper left")

plt.tight_layout()
plt.show()