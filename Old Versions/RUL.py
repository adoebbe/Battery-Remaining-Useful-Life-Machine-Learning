import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Import and Engineer Features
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


# Engineer ratio feature (charge transfer resistance / internal resistance)
df['Rct_Re_ratio'] = df['Rct'] / (df['Re'] + 1e-6)

# Select features (including cycle progression via 'test_id')
feature_cols = [
    'ambient_temperature',
    'type',
    'Re',
    'Rct',
    'test_id',
    'Rct_Re_ratio',
]
target_col = 'Capacity'

X = df[feature_cols]
y = df[target_col]

# 2. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train Optimized Random Forest Regressor
model = RandomForestRegressor(
    n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

# 4. Global Model Evaluation
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("--- Global Model Performance ---")
print(f"Optimized RMSE: {rmse:.4f}")
print(f"Optimized R² Score: {r2:.4f}")

# ==========================================
# 5. PLOT A: Actual vs. Predicted Scatter Plot
# ==========================================
plt.figure(figsize=(8, 6), dpi=100)
sns.set_theme(style="whitegrid")

sns.scatterplot(
    x=y_test, y=predictions, alpha=0.6, color="royalblue", edgecolor="k", s=40
)
min_val = min(y_test.min(), predictions.min())
max_val = max(y_test.max(), predictions.max())
plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="crimson",
    linestyle="--",
    linewidth=2,
    label="Ideal Fit (1:1)",
)

plt.title(
    "Optimized Random Forest: Actual vs. Predicted Capacity",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
plt.xlabel("Actual Capacity", fontsize=12)
plt.ylabel("Predicted Capacity", fontsize=12)
plt.legend(frameon=True, facecolor="white")

text_str = f"RMSE = {rmse:.4f}\n$R^2$ = {r2:.3f}"
props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray')
plt.gca().text(
    0.05,
    0.95,
    text_str,
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment='top',
    bbox=props,
)

plt.tight_layout()
plt.savefig("optimized_actual_vs_predicted.png")
plt.show()

# ==========================================================
# 6. PLOT B: Individual Battery Degradation Lifecycle Curve
# ==========================================================
# Pick a specific battery ID from the dataset to visualize its trajectory over time
target_battery_id = (
    df['battery_id'].unique()[0]
)  # Selects the first available battery ID
battery_subset = df[df['battery_id'] == target_battery_id].sort_values('test_id')

# Extract features and ground truth for this specific battery
X_battery = battery_subset[feature_cols]
actual_curve = battery_subset['Capacity']
predicted_curve = model.predict(X_battery)

# Plotting the time-series degradation curve
plt.figure(figsize=(10, 5), dpi=100)

plt.plot(
    battery_subset['test_id'],
    actual_curve,
    label="Actual Capacity",
    color="darkorange",
    linewidth=2.5,
)


plt.title(
    f"Battery Life Degradation Curve Over Time (Battery ID: {target_battery_id})",
    fontsize=14,
    fontweight="bold",
    pad=15,
)
plt.xlabel("Test Cycle / Sequence (test_id)", fontsize=12)
plt.ylabel("Capacity", fontsize=12)
plt.legend(frameon=True, facecolor="white", fontsize=11)

plt.tight_layout()
plt.savefig(f"battery_{target_battery_id}_degradation_curve.png")
plt.show()
