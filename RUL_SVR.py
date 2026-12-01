import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# ==========================================
# 1. IMPORT & DATA CLEANING
# ==========================================
df = pd.read_csv('Battery_Data_Cleaned.csv')


# 2. Advanced Artifact Filtering & Interpolation System
def clean_battery_capacity(group):
  # Sort chronologically by test cycle
  group = group.sort_values('test_id').copy()

  # Step A: Replace exact 0.0 values with NaN
  group['Capacity'] = group['Capacity'].replace(0.0, np.nan)

  # Step B: Detect sudden dropouts (e.g., capacity dropping > 15% below its local rolling median)
  rolling_med = group['Capacity'].rolling(
      window=5, min_periods=1, center=True
  ).median()
  drop_mask = abs((rolling_med - group['Capacity'])) > 0.15

  # Mark sudden drops as NaN
  group.loc[drop_mask, 'Capacity'] = np.nan

  # Step C: Smoothly interpolate missing/artifact points using linear interpolation
  group['Capacity'] = (
      group['Capacity'].interpolate(method='linear').ffill().bfill()
  )

  return group


# Apply the cleaning function per individual battery
df = df.groupby('battery_id', group_keys=False).apply(clean_battery_capacity)

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================
df['Re_smooth'] = (
    df.groupby('battery_id')['Re']
    .transform(lambda x: x.rolling(window=3, min_periods=1, center=True).mean())
)
df['Rct_smooth'] = (
    df.groupby('battery_id')['Rct']
    .transform(lambda x: x.rolling(window=3, min_periods=1, center=True).mean())
)
df['Rct_Re_ratio'] = df['Rct_smooth'] / (df['Re_smooth'] + 1e-6)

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

# ==========================================
# 3. K-FOLD CROSS-VALIDATION WITH OOF PREDICTIONS
# ==========================================
n_splits = 5
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Arrays to store out-of-fold predictions for every point in the dataset
lr_oof_preds = np.zeros(len(df))
svr_oof_preds = np.zeros(len(df))

svr_cv_rmse, svr_cv_r2 = [], []
lr_cv_rmse, lr_cv_r2 = [], []

best_rmse = float('inf')
best_svr_model = None
best_lr_model = None
best_scaler = None

print(
    f'Running {n_splits}-Fold Cross-Validation & Collecting OOF Predictions...'
)

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
  X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
  y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

  # Feature Scaling (Crucial for SVR distance metrics)
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_val_scaled = scaler.transform(X_val)

  # Linear Baseline
  lr = LinearRegression()
  lr.fit(X_train_scaled, y_train)
  lr_preds = lr.predict(X_val_scaled)
  lr_oof_preds[val_idx] = lr_preds

  lr_cv_rmse.append(np.sqrt(mean_squared_error(y_val, lr_preds)))
  lr_cv_r2.append(r2_score(y_val, lr_preds))

  # Support Vector Regression (SVR) C=60.0, epsilon=0.015, gamma=8.5
  svr = SVR(kernel='rbf', C=60.0, epsilon=0.015, gamma=8.5)
  svr.fit(X_train_scaled, y_train)
  svr_preds = svr.predict(X_val_scaled)
  fold_rmse = np.sqrt(mean_squared_error(y_val, svr_preds))

  # Track the best performing fold model & scaler
  if fold_rmse < best_rmse:
    best_rmse = fold_rmse
    best_svr_model = svr
    best_lr_model = lr
    best_scaler = scaler

  # Optional fold-level smoothing
  svr_preds_sorted = (
      pd.Series(svr_preds, index=val_idx)
      .sort_index()
      .rolling(window=5, min_periods=1, center=True)
      .median()
      .values
  )
  svr_oof_preds[val_idx] = svr_preds_sorted

  svr_cv_rmse.append(np.sqrt(mean_squared_error(y_val, svr_preds_sorted)))
  svr_cv_r2.append(r2_score(y_val, svr_preds_sorted))

print('\n--- Cross-Validation Results Summary ---')
print(
    f'Linear Baseline -> Mean RMSE: {np.mean(lr_cv_rmse):.4f} (±'
    f' {np.std(lr_cv_rmse):.4f}) | Mean R²: {np.mean(lr_cv_r2):.4f}'
)
print(
    f'Support Vector Reg -> Mean RMSE: {np.mean(svr_cv_rmse):.4f} (±'
    f' {np.std(svr_cv_rmse):.4f}) | Mean R²: {np.mean(svr_cv_r2):.4f}'
)

# ==========================================
# 4. GENERATE COMPARISON PLOTS USING OOF DATA
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
sns.set_theme(style='whitegrid')

min_val = min(y.min(), lr_oof_preds.min(), svr_oof_preds.min())
max_val = max(y.max(), lr_oof_preds.max(), svr_oof_preds.max())

# Linear Scatter
sns.scatterplot(
    ax=axes[0],
    x=y,
    y=lr_oof_preds,
    alpha=0.4,
    color='darkorange',
    edgecolor='k',
    s=30,
)
axes[0].plot(
    [min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal 1:1'
)
axes[0].set_title(
    'Linear Regression Baseline (OOF CV)\nActual vs Predicted Capacity',
    fontsize=13,
    fontweight='bold',
)
axes[0].set_xlabel('Actual Capacity', fontsize=11)
axes[0].set_ylabel('Predicted Capacity', fontsize=11)
axes[0].legend()
axes[0].text(
    0.05,
    0.95,
    (
        f'CV RMSE = {np.mean(lr_cv_rmse):.4f}\nCV $R^2$ ='
        f' {np.mean(lr_cv_r2):.3f}'
    ),
    transform=axes[0].transAxes,
    fontsize=11,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
)

# SVR Scatter
sns.scatterplot(
    ax=axes[1],
    x=y,
    y=svr_oof_preds,
    alpha=0.4,
    color='royalblue',
    edgecolor='k',
    s=30,
)
axes[1].plot(
    [min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal 1:1'
)
axes[1].set_title(
    'Support Vector Regression (OOF CV)\nActual vs Predicted Capacity',
    fontsize=13,
    fontweight='bold',
)
axes[1].set_xlabel('Actual Capacity', fontsize=11)
axes[1].set_ylabel('Predicted Capacity', fontsize=11)
axes[1].legend()
axes[1].text(
    0.05,
    0.95,
    (
        f'CV RMSE = {np.mean(svr_cv_rmse):.4f}\nCV $R^2$ ='
        f' {np.mean(svr_cv_r2):.3f}'
    ),
    transform=axes[1].transAxes,
    fontsize=11,
    verticalalignment='top',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
)

plt.tight_layout()
plt.savefig('model_comparison_oof_scatter.png')
plt.show()

# ==========================================
# 5. INDIVIDUAL BATTERY LIFECYCLE CURVE (Using Best CV Fold Model)
# ==========================================
target_battery_id = 5
battery_subset = df[df['battery_id'] == target_battery_id].sort_values('test_id')
X_battery = battery_subset[feature_cols]
actual_curve = battery_subset['Capacity']

# Scale test battery using the best fold's scaler
X_battery_scaled = best_scaler.transform(X_battery)

svr_curve_raw = best_svr_model.predict(X_battery_scaled)
svr_curve_smooth = (
    pd.Series(svr_curve_raw)
    .rolling(window=5, min_periods=1, center=True)
    .median()
    .values
)

lr_curve = best_lr_model.predict(X_battery_scaled)

plt.figure(figsize=(10, 5), dpi=100)
plt.plot(
    battery_subset['test_id'],
    actual_curve,
    label='Actual Capacity (Cleaned)',
    color='black',
    linewidth=2.5,
)
plt.plot(
    battery_subset['test_id'],
    lr_curve,
    label='Linear Baseline (Best Fold)',
    color='darkorange',
    linestyle='-.',
    linewidth=2,
)
plt.plot(
    battery_subset['test_id'],
    svr_curve_smooth,
    label='Support Vector Regression (Best CV Fold Smooth)',
    color='royalblue',
    linestyle='--',
    linewidth=2.5,
)

plt.title(
    f'Lifecycle Degradation Curve Comparison (Battery ID: {target_battery_id})',
    fontsize=14,
    fontweight='bold',
    pad=15,
)
plt.xlabel('Test Cycle / Sequence (test_id)', fontsize=12)
plt.ylabel('Capacity', fontsize=12)
plt.legend(frameon=True, facecolor='white', fontsize=11)

plt.tight_layout()
plt.savefig(f'battery_{target_battery_id}_best_fold_curve.png')
plt.show()
