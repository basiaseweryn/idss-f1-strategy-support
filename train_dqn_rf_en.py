import os
from datetime import datetime
from stable_baselines3 import DQN
from stable_baselines3.common.logger import configure
from f1_env import F1PitStopEnv

# ==============================================================================
# 1. CONFIGURE THE LOG DIRECTORY TO SAVE TRAINING PROGRESS
# ==============================================================================
log_dir = "./logs_dqn_rf/"
os.makedirs(log_dir, exist_ok=True)

# Save progress to the console ('stdout'), a text log ('log.txt'), and data file ('progress.csv')
new_logger = configure(log_dir, ["stdout", "log", "csv"])

# ==============================================================================
# 2. INITIALIZE THE ENVIRONMENT AND DQN AGENT
# ==============================================================================
env = F1PitStopEnv(sim_path="sim_rf.pkl", cols_path="rf_feature_columns.pkl", total_laps=55)

model = DQN(
    policy="MlpPolicy",
    env=env,
    learning_rate=1e-3,
    buffer_size=50_000,
    learning_starts=1_000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    verbose=1
)

# Connect the logger to the model
model.set_logger(new_logger)

# ==============================================================================
# 3. TRAIN AND SAVE THE AGENT
# ==============================================================================
print("Iniciando entrenamiento de DQN (Simulador RF)...")
model.learn(total_timesteps=50_000)

model.save("dqn_f1_rf")
print("Agente guardado como 'dqn_f1_rf.zip'")

# ==============================================================================
# 4. TEST SIMULATION AND SAVE RESULTS TO A FILE
# ==============================================================================
obs, _ = env.reset(options={
    "start_position": 8,
    "start_compound_idx": 0,  # 0=SOFT, 1=MEDIUM, 2=HARD
    "air_temp": 25.0,
    "track_temp": 38.0,
    "rainfall": 0.0
})

compounds = ["SOFT", "MEDIUM", "HARD"]
incidents = ["NONE", "SC", "VSC"]
done = False
total_reward = 0.0

# List to store the lines of the final report
lineas_resultado = [
    f"=== REPORTE DE SIMULACIÓN DQN (RF) - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===",
    f"Salida -> Posición: P{int(env.position)} | Compuesto inicial: {compounds[env.compound_idx]}"
]

while not done:
    action, _ = model.predict(obs, deterministic=True)
    action = int(action)

    if action > 0:
        linea_pit = (f"  [Vuelta {env.lap}] PIT STOP -> Monta {compounds[action - 1]} "
                     f"(Incidente: {incidents[env.incident_idx]}, Posición antes de parar: P{int(env.position)})")
        lineas_resultado.append(linea_pit)

    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

lineas_resultado.append(
    f"Meta -> Posición final: P{int(info['position'])} | "
    f"Total paradas: {info['pit_stops']} | Recompensa total: {total_reward:.2f}"
)

# Print to the console and save to a separate .txt file
texto_final = "\n".join(lineas_resultado)
print("\n" + texto_final)

ruta_resultado = os.path.join(log_dir, "resultado_simulacion_rf.txt")
with open(ruta_resultado, "w", encoding="utf-8") as f:
    f.write(texto_final + "\n")

print(f"\nProgreso y resultado guardados en la carpeta '{log_dir}'")