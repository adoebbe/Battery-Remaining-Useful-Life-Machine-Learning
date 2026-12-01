import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Import Dataset
df = pd.read_csv('Battery_Data_Cleaned.csv')


# 2. Advanced Artifact Filtering & Interpolation System
def clean_battery_capacity(group):
  # Sort chronologically by test cycle
  group = group.sort_values('test_id').copy()

  # Step A: Replace exact 0.0 values with NaN
  group['Capacity'] = group['Capacity'].replace(0.0, np.nan)

  # Step B: Detect sudden dropouts (e.g., capacity dropping > 15% below its local rolling median)
  rolling_med = group['Capacity'].rolling(window=5, min_periods=1, center=True).median()
  drop_mask = abs((rolling_med - group['Capacity'])) > 0.15

  # Mark sudden drops as NaN
  group.loc[drop_mask, 'Capacity'] = np.nan

  # Step C: Smoothly interpolate missing/artifact points using linear interpolation
  group['Capacity'] = group['Capacity'].interpolate(method='linear').ffill().bfill()

  return group


# Apply the cleaning function per individual battery
df = df.groupby('battery_id', group_keys=False).apply(clean_battery_capacity)

# 3. Feature Engineering: Smoothed Rolling Resistance & Ratios
# This prevents single-cycle measurement spikes from creating jagged tree jumps
df['Re_smooth'] = (
    df.groupby('battery_id')['Re']
    .transform(lambda x: x.rolling(window=3, min_periods=1, center=True).mean())
)
df['Rct_smooth'] = (
    df.groupby('battery_id')['Rct']
    .transform(lambda x: x.rolling(window=3, min_periods=1, center=True).mean())
)
df['Rct_Re_ratio'] = df['Rct_smooth'] / (df['Re_smooth'] + 1e-6)

# Select features
feature_cols = [
    'ambient_temperature',
    'type',
    'Re_smooth',
    'Rct_smooth',
    'test_id',
    'Rct_Re_ratio',
]
target_col = 'Capacity'

X = df[feature_cols]
y = df[target_col]

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train Linear Regression Baseline
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
lr_r2 = r2_score(y_test, lr_preds)

# 6. Train Optimized Random Forest Regressor
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    #min_samples_leaf=8,
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)
rf_raw_preds = rf_model.predict(X_test)

rf_rmse = np.sqrt(mean_squared_error(y_test, rf_raw_preds))
rf_r2 = r2_score(y_test, rf_raw_preds)

print("--- Model Comparison ---")
print(
    f"Linear Baseline  --> RMSE: {lr_rmse:.4f} | R² Score: {lr_r2:.4f}"
)
print(
    f"Random Forest    --> RMSE: {rf_rmse:.4f} | R² Score: {rf_r2:.4f}"
)

# ==========================================================
# 7. PLOT A: Side-by-Side Actual vs. Predicted Scatter Plots
# ==========================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
sns.set_theme(style="whitegrid")

min_val = min(y_test.min(), lr_preds.min(), rf_raw_preds.min())
max_val = max(y_test.max(), lr_preds.max(), rf_raw_preds.max())

# Linear Baseline Scatter
sns.scatterplot(
    ax=axes[0],
    x=y_test,
    y=lr_preds,
    alpha=0.5,
    color="darkorange",
    edgecolor="k",
    s=40,
)
axes[0].plot(
    [min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal 1:1"
)
axes[0].set_title(
    "Linear Regression Baseline\nActual vs Predicted Capacity",
    fontsize=13,
    fontweight="bold",
)
axes[0].set_xlabel("Actual Capacity", fontsize=11)
axes[0].set_ylabel("Predicted Capacity", fontsize=11)
axes[0].legend()
axes[0].text(
    0.05,
    0.95,
    f"RMSE = {lr_rmse:.4f}\n$R^2$ = {lr_r2:.3f}",
    transform=axes[0].transAxes,
    fontsize=11,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)

# Random Forest Scatter
sns.scatterplot(
    ax=axes[1],
    x=y_test,
    y=rf_raw_preds,
    alpha=0.5,
    color="royalblue",
    edgecolor="k",
    s=40,
)
axes[1].plot(
    [min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal 1:1"
)
axes[1].set_title(
    "Optimized Random Forest\nActual vs Predicted Capacity",
    fontsize=13,
    fontweight="bold",
)
axes[1].set_xlabel("Actual Capacity", fontsize=11)
axes[1].set_ylabel("Predicted Capacity", fontsize=11)
axes[1].legend()
axes[1].text(
    0.05,
    0.95,
    f"RMSE = {rf_rmse:.4f}\n$R^2$ = {rf_r2:.3f}",
    transform=axes[1].transAxes,
    fontsize=11,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)

plt.tight_layout()
plt.savefig("model_comparison_scatter.png")
plt.show()

# ==========================================================
# 8. PLOT B: Individual Battery Lifecycle Curve Comparison
# ==========================================================
target_battery_id = 47
battery_subset = df[df['battery_id'] == target_battery_id].sort_values('test_id')

X_battery = battery_subset[feature_cols]
actual_curve = battery_subset['Capacity']

# Predictions for specific battery
lr_curve = lr_model.predict(X_battery)
rf_raw_curve = rf_model.predict(X_battery)
rf_smooth_curve = (
    pd.Series(rf_raw_curve)
    .rolling(window=5, min_periods=1, center=True)
    .median()
    .values
)

plt.figure(figsize=(10, 5), dpi=100)
plt.plot(
    battery_subset['test_id'],
    actual_curve,
    label="Actual Capacity (Cleaned)",
    color="black",
    linewidth=2.5,
)
plt.plot(
    battery_subset['test_id'],
    lr_curve,
    label="Linear Baseline",
    color="darkorange",
    linestyle="-.",
    linewidth=2,
)
plt.plot(
    battery_subset['test_id'],
    rf_smooth_curve,
    label="Random Forest (Smooth)",
    color="dodgerblue",
    linestyle="--",
    linewidth=2.5,
)

plt.title(
    f"Lifecycle Degradation Curve Comparison (Battery ID: {target_battery_id})",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
plt.xlabel("Test Cycle / Sequence (test_id)", fontsize=12)
plt.ylabel("Capacity", fontsize=12)
plt.legend(frameon=True, facecolor="white", fontsize=11)

plt.tight_layout()
plt.savefig(f"battery_{target_battery_id}_model_comparison_curve.png")
plt.show()
