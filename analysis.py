import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Make plots look better
sns.set(style="whitegrid")

# Create plots folder if not exists (relative to project root)
os.makedirs("plots", exist_ok=True)

# ============================
# 1. Load Dataset
# ============================
tips = sns.load_dataset("tips")
print("Dataset Loaded Successfully!\n")
print(tips.head())


# ============================
# 2. Basic Exploration
# ============================
print("\n=== BASIC INFO ===")
print(tips.info())

print("\n=== SUMMARY STATISTICS ===")
print(tips.describe(include="all"))

print("\nMissing Values:")
print(tips.isna().sum())


# ============================
# 3. Feature Engineering
# ============================
tips['tip_pct'] = 100 * tips['tip'] / tips['total_bill']
print("\nAdded 'tip_pct' column successfully!")
print(tips.head())


# ============================
# 4. EDA (Numeric + Group Analysis)
# ============================
print("\n=== GROUPED STATS BY DAY ===")
print(tips.groupby('day')[['total_bill', 'tip', 'tip_pct']].agg(['mean', 'median', 'count']))

print("\n=== TIP PERCENT BY DAY & TIME ===")
pivot_table = tips.pivot_table(values='tip_pct', index='day', columns='time', aggfunc='mean')
print(pivot_table)


# ============================
# 5. Visualizations
# ============================

# ---- Plot 1: Total Bill Distribution ----
plt.figure(figsize=(8,5))
sns.histplot(tips['total_bill'], bins=20, kde=True)
plt.title("Total Bill Distribution")
plt.xlabel("Total Bill")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("plots/total_bill_distribution.png")
plt.close()

# ---- Plot 2: Tip Percentage by Day ----
plt.figure(figsize=(8,5))
sns.boxplot(x='day', y='tip_pct', data=tips)
plt.title("Tip Percentage by Day")
plt.xlabel("Day of Week")
plt.ylabel("Tip %")
plt.tight_layout()
plt.savefig("plots/tip_percentage_by_day.png")
plt.close()

# ---- Plot 3: Tip vs Total Bill + Regression ----
plt.figure(figsize=(8,6))
sns.scatterplot(x='total_bill', y='tip', hue='time', style='sex', data=tips)
sns.regplot(x='total_bill', y='tip', data=tips, scatter=False, ci=None, color='black')
plt.title("Tip vs Total Bill with Regression Line")
plt.tight_layout()
plt.savefig("plots/tip_vs_totalbill_regression.png")
plt.close()

# ---- Plot 4: Correlation Heatmap ----
plt.figure(figsize=(6,5))
corr = tips.select_dtypes(include=[np.number]).corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/correlation_heatmap.png")
plt.close()

print("\nAll plots saved inside the 'plots' folder.")


# ============================
# 6. Simple NumPy Linear Regression
# ============================

x = tips['total_bill'].values
y = tips['tip'].values

# Fit line: tip = a*bill + b
a, b = np.polyfit(x, y, 1)

print(f"\nLinear Regression Fit (NumPy): tip = {a:.3f} * total_bill + {b:.3f}")

y_pred = a * x + b

rmse = np.sqrt(np.mean((y - y_pred)**2))
print(f"RMSE = {rmse:.3f}")

# Plot linear regression separately
plt.figure(figsize=(8,6))
plt.scatter(x, y, alpha=0.6)
plt.plot(np.sort(x), a*np.sort(x) + b, color="red")
plt.xlabel("Total Bill")
plt.ylabel("Tip")
plt.title("NumPy Linear Regression Fit")
plt.tight_layout()
plt.savefig("plots/numpy_linear_regression_fit.png")
plt.close()

print("\nLinear Regression plot saved successfully!")

print("\n=== PROJECT COMPLETED SUCCESSFULLY ===")
