import re
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ==============================================================================
# 1. LOAD AND CLEAN THE DATA
# ==============================================================================
# low_memory=False prevents warnings about mixed types in the gap columns
df = pd.read_csv("f1_race_states_combined_2021_2026.csv", low_memory=False)

# Function to convert text such as '+1 LAP' into seconds and fill missing values
def clean_gap(val):
    if pd.isna(val):
        return 99.0  # High value representing "clear air" (1st or last position)
    val_str = str(val).strip().upper()
    if 'LAP' in val_str:
        match = re.search(r'\d+', val_str)
        laps = int(match.group()) if match else 1
        return min(laps * 90.0, 99.0)  # Approximation capped at 99.0 to control the scale
    try:
        return float(val_str)
    except ValueError:
        return np.nan

# Clean the gaps to the cars ahead and behind
df['GapToCarAhead'] = df['GapToCarAhead'].apply(clean_gap)
df['GapToCarBehind'] = df['GapToCarBehind'].apply(clean_gap)

# Ensure the remaining numeric columns do not contain hidden text
num_cols = ['LapNumber', 'TyreLife', 'AirTemp', 'TrackTemp', 'Rainfall', 'Position']
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Remove rows that contain null values after conversion
df = df.dropna(subset=num_cols + ['GapToCarAhead', 'GapToCarBehind'])

# ==============================================================================
# 2. CREATE TEMPORAL TRANSITIONS (LAP t -> LAP t+1)
# ==============================================================================
# Group by year, Grand Prix, and driver to avoid mixing races from different seasons
# (Check that the year column in your CSV is named exactly 'Year')
group_cols = ['Year', 'GrandPrix', 'Driver']
df = df.sort_values(by=group_cols + ['LapNumber']).reset_index(drop=True)

# Bring the next lap's state (t+1) into the current lap's row (t)
df['Next_Position'] = df.groupby(group_cols)['Position'].shift(-1)
df['Next_GapAhead'] = df.groupby(group_cols)['GapToCarAhead'].shift(-1)
df['Next_GapBehind'] = df.groupby(group_cols)['GapToCarBehind'].shift(-1)

# Remove the last lap of each driver in each race (there is no following lap)
df = df.dropna(subset=['Next_Position', 'Next_GapAhead', 'Next_GapBehind'])

# ==============================================================================
# 3. PREPARE VARIABLES (FEATURES AND TARGETS)
# ==============================================================================
features = [
    'LapNumber', 'TyreLife', 'AirTemp', 'TrackTemp', 'Rainfall',
    'GapToCarAhead', 'GapToCarBehind', 'Position', 'PittedThisLap',
    'Compound', 'IncidentStatus'
]
targets = ['Next_Position', 'Next_GapAhead', 'Next_GapBehind']

X = df[features].copy()
y = df[targets].copy()

# Convert Boolean and categorical variables to numeric format
X['PittedThisLap'] = X['PittedThisLap'].astype(int)
X = pd.get_dummies(X, columns=['Compound', 'IncidentStatus'], drop_first=False)

# Save the exact column order (required for use in Gymnasium and Streamlit)
joblib.dump(list(X.columns), "rf_feature_columns.pkl")

# Split into training (80%) and test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==============================================================================
# 4. TRAIN THE 3 INDEPENDENT RANDOM FOREST MODELS
# ==============================================================================
# Training one model per target prevents the seconds scale (0-99) from overshadowing position (1-20)
print("Entrenando los 3 modelos del simulador Random Forest...")

rf_params = {
    'n_estimators': 100,  # Number of trees
    'max_depth': 15,      # Maximum depth to prevent overfitting and excessively large files
    'n_jobs': -1,         # Use all available CPU cores
    'random_state': 42
}

rf_pos = RandomForestRegressor(**rf_params)
rf_ahead = RandomForestRegressor(**rf_params)
rf_behind = RandomForestRegressor(**rf_params)

rf_pos.fit(X_train, y_train['Next_Position'])
rf_ahead.fit(X_train, y_train['Next_GapAhead'])
rf_behind.fit(X_train, y_train['Next_GapBehind'])

# ==============================================================================
# 5. EVALUATION AND EXPORT
# ==============================================================================
mae_pos = mean_absolute_error(y_test['Next_Position'], rf_pos.predict(X_test))
mae_ahead = mean_absolute_error(y_test['Next_GapAhead'], rf_ahead.predict(X_test))
mae_behind = mean_absolute_error(y_test['Next_GapBehind'], rf_behind.predict(X_test))

print(f"Error medio (MAE) en Posición: +/- {mae_pos:.2f} posiciones")
print(f"Error medio (MAE) en Gap Ahead: +/- {mae_ahead:.2f} segundos")
print(f"Error medio (MAE) en Gap Behind: +/- {mae_behind:.2f} segundos")

# Save the 3 models together in a dictionary inside a single file
modelos_rf = {
    'pos': rf_pos,
    'ahead': rf_ahead,
    'behind': rf_behind
}
joblib.dump(modelos_rf, "sim_rf.pkl")
print("Simulador guardado correctamente en 'sim_rf.pkl'")