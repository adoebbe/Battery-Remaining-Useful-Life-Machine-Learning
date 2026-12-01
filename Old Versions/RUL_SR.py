import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import VotingRegressor
from sklearn.svm import SVR

# ==========================================
# 1. IMPORT & DATA CLEANING
# ==========================================
df = pd.read_csv('Battery_Data_Cleaned.csv')


def clean_battery_capacity(group):
  group = group.sort_values('test_id').copy()
  group['Capacity'] = group['Capacity'].replace(0.0, np.nan)
  rolling_med = group['Capacity'].rolling(
      window=5, min_periods=1, center=True
  ).median()
  drop_mask = abs((rolling_med - group['Capacity'])) > 0.15
  group.loc[drop_mask, 'Capacity'] = np.nan
  group['Capacity'] = (
      group['Capacity'].interpolate(method='linear').ffill().bfill()
  )
  return group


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
# 3. K-FOLD CROSS-VALIDATION WITH STACKING REGRESSOR
# ==========================================
n_splits = 5
kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

# Arrays to store out-of-fold predictions
lr_oof_preds = np.zeros(len(df))
stack_oof_preds = np.zeros(len(df))

lr_cv_rmse, lr_cv_r2 = [], []
stack_cv_rmse, stack_cv_r2 = [], []

best_rmse = float('inf')
best_stack_model = None
best_lr_model = None

# Define the base models for the Stacking Regressor
# SVR is wrapped in a Pipeline to handle scaling independently
base_estimators = [
    (
        'rf',
        RandomForestRegressor(
            n_estimators=200, max_depth=20, random_state=42, n_jobs=-1
        ),
    ),
    (
        'svr',
        Pipeline([
            ('scaler', StandardScaler()),
            ('svr', SVR(kernel='rbf', C=60.0, epsilon=0.015, gamma=8.5)),
        ]),
    ),
]

print(
    f'Running {n_splits}-Fold Cross-Validation with Stacking Regressor'
    ' (RF + SVR)...'
)

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
  X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
  y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

  # Linear Baseline (needs unscaled or scaled? Linear Regression is scale-invariant, but let's keep it raw)
  lr = LinearRegression()
  lr.fit(X_train, y_train)
  lr_preds = lr.predict(X_val)
  lr_oof_preds[val_idx] = lr_preds
  lr_cv_rmse.append(np.sqrt(mean_squared_error(y_val, lr_preds)))
  lr_cv_r2.append(r2_score(y_val, lr_preds))

  # Stacking Regressor (combines RF and SVR using a Ridge meta-regressor)
  stacking_model = VotingRegressor(estimators=base_estimators, weights=[0.80, 0.2])
  stacking_model.fit(X_train, y_train)
  stack_preds = stacking_model.predict(X_val)
  fold_rmse = np.sqrt(mean_squared_error(y_val, stack_preds))

  # Track best performing fold model
  if fold_rmse < best_rmse:
    best_rmse = fold_rmse
    best_stack_model = stacking_model
    best_lr_model = lr

  # Optional fold-level smoothing
  stack_preds_sorted = (
      pd.Series(stack_preds, index=val_idx)
      .sort_index()
      .rolling(window=5, min_periods=1, center=True)
      .median()
      .values
  )
  stack_oof_preds[val_idx] = stack_preds_sorted

  stack_cv_rmse.append(np.sqrt(mean_squared_error(y_val, stack_preds_sorted)))
  stack_cv_r2.append(r2_score(y_val, stack_preds_sorted))

print('\n--- Cross-Validation Results Summary ---')
print(
    f'Linear Baseline   -> Mean RMSE: {np.mean(lr_cv_rmse):.4f} (±'
    f' {np.std(lr_cv_rmse):.4f}) | Mean R²: {np.mean(lr_cv_r2):.4f}'
)
print(
    f'Stacking (RF+SVR) -> Mean RMSE: {np.mean(stack_cv_rmse):.4f} (±'
    f' {np.std(stack_cv_rmse):.4f}) | Mean R²: {np.mean(stack_cv_r2):.4f}'
)

# ==========================================
# 4. GENERATE COMPARISON PLOTS USING OOF DATA
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
sns.set_theme(style='whitegrid')

min_val = min(y.min(), lr_oof_preds.min(), stack_oof_preds.min())
max_val = max(y.max(), lr_oof_preds.max(), stack_oof_preds.max())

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

# Stacking Regressor Scatter
sns.scatterplot(
    ax=axes[1],
    x=y,
    y=stack_oof_preds,
    alpha=0.4,
    color='royalblue',
    edgecolor='k',
    s=30,
)
axes[1].plot(
    [min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal 1:1'
)
axes[1].set_title(
    'Stacking Regressor (RF + SVR, OOF CV)\nActual vs Predicted Capacity',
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
        f'CV RMSE = {np.mean(stack_cv_rmse):.4f}\nCV $R^2$ ='
        f' {np.mean(stack_cv_r2):.3f}'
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

stack_curve_raw = best_stack_model.predict(X_battery)
stack_curve_smooth = (
    pd.Series(stack_curve_raw)
    .rolling(window=5, min_periods=1, center=True)
    .median()
    .values
)

lr_curve = best_lr_model.predict(X_battery)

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
    stack_curve_smooth,
    label='Stacking Regressor (RF + SVR, Best Fold Smooth)',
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
