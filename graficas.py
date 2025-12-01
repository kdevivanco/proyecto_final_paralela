import pandas as pd
import matplotlib.pyplot as plt

# ==========================
# 1. BLOQUEANTE (BLOCKING)
# ==========================

# Leer archivo blocking
df_block = pd.read_csv("results_blocking_totales.csv")
print("Columnas BLOCKING:", df_block.columns)

# Promedio por (Procesos, Grid_Size)
block_prom = (
    df_block
    .groupby(["Procesos", "Grid_Size"], as_index=False)["Tiempo_sec"]
    .mean()
    .rename(columns={"Tiempo_sec": "Tiempo_blocking"})
)

print("\n=== Promedios BLOCKING ===")
print(block_prom)

# Baseline: 2 procesos (blocking)
base_block = (
    block_prom[block_prom["Procesos"] == 2]
    .set_index("Grid_Size")["Tiempo_blocking"]
)

rows_block = []
for _, r in block_prom.iterrows():
    p = int(r["Procesos"])
    n = int(r["Grid_Size"])
    t = r["Tiempo_blocking"]
    S = base_block[n] / t
    E = S / p
    rows_block.append([p, n, t, S, E])

block_stats = pd.DataFrame(
    rows_block,
    columns=["Procesos", "Grid_Size", "Tiempo_blocking",
             "Speedup_blocking", "Eficiencia_blocking"]
)

print("\n=== Stats BLOCKING (speedup y eficiencia) ===")
print(block_stats)

# Plot tiempo blocking
plt.figure()
for p, grp in block_stats.groupby("Procesos"):
    g = grp.sort_values("Grid_Size")
    plt.plot(g["Grid_Size"], g["Tiempo_blocking"], marker="o",
             label=f"{p} procesos (blocking)")
plt.xlabel("Grid_Size")
plt.ylabel("Tiempo promedio (s)")
plt.title("BLOCKING - Tiempo promedio vs Grid_Size")
plt.legend()
plt.tight_layout()
plt.savefig("blocking_tiempo.png")

# Plot speedup blocking
plt.figure()
for p, grp in block_stats.groupby("Procesos"):
    g = grp.sort_values("Grid_Size")
    plt.plot(g["Grid_Size"], g["Speedup_blocking"], marker="o",
             label=f"{p} procesos")
plt.xlabel("Grid_Size")
plt.ylabel("Speedup (vs 2 procesos blocking)")
plt.title("BLOCKING - Speedup")
plt.legend()
plt.tight_layout()
plt.savefig("blocking_speedup.png")

# Plot eficiencia blocking
plt.figure()
for p, grp in block_stats.groupby("Procesos"):
    g = grp.sort_values("Grid_Size")
    plt.plot(g["Grid_Size"], g["Eficiencia_blocking"], marker="o",
             label=f"{p} procesos")
plt.xlabel("Grid_Size")
plt.ylabel("Eficiencia")
plt.title("BLOCKING - Eficiencia paralela")
plt.legend()
plt.tight_layout()
plt.savefig("blocking_eficiencia.png")


# ==========================
# 2. NO BLOQUEANTE (NON-BLOCKING)
# ==========================

df_nb = pd.read_csv("results_nonblocking_totales.csv")
print("\nColumnas NON-BLOCKING:", df_nb.columns)

# Promedio por (Procesos, Grid_Size)
nb_prom = (
    df_nb
    .groupby(["Procesos", "Grid_Size"], as_index=False)["Tiempo_sec"]
    .mean()
    .rename(columns={"Tiempo_sec": "Tiempo_nonblocking"})
)

print("\n=== Promedios NON-BLOCKING ===")
print(nb_prom)

# Baseline: 2 procesos (non-blocking)
base_nb = (
    nb_prom[nb_prom["Procesos"] == 2]
    .set_index("Grid_Size")["Tiempo_nonblocking"]
)

rows_nb = []
for _, r in nb_prom.iterrows():
    p = int(r["Procesos"])
    n = int(r["Grid_Size"])
    t = r["Tiempo_nonblocking"]
    S = base_nb[n] / t
    E = S / p
    rows_nb.append([p, n, t, S, E])

nb_stats = pd.DataFrame(
    rows_nb,
    columns=["Procesos", "Grid_Size", "Tiempo_nonblocking",
             "Speedup_nonblocking", "Eficiencia_nonblocking"]
)

print("\n=== Stats NON-BLOCKING (speedup y eficiencia) ===")
print(nb_stats)

# Plot tiempo non-blocking
plt.figure()
for p, grp in nb_stats.groupby("Procesos"):
    g = grp.sort_values("Grid_Size")
    plt.plot(g["Grid_Size"], g["Tiempo_nonblocking"], marker="o",
             label=f"{p} procesos (non-blocking)")
plt.xlabel("Grid_Size")
plt.ylabel("Tiempo promedio (s)")
plt.title("NON-BLOCKING - Tiempo promedio vs Grid_Size")
plt.legend()
plt.tight_layout()
plt.savefig("nonblocking_tiempo.png")

# Plot speedup non-blocking
plt.figure()
for p, grp in nb_stats.groupby("Procesos"):
    g = grp.sort_values("Grid_Size")
    plt.plot(g["Grid_Size"], g["Speedup_nonblocking"], marker="o",
             label=f"{p} procesos")
plt.xlabel("Grid_Size")
plt.ylabel("Speedup (vs 2 procesos non-blocking)")
plt.title("NON-BLOCKING - Speedup")
plt.legend()
plt.tight_layout()
plt.savefig("nonblocking_speedup.png")

# Plot eficiencia non-blocking
plt.figure()
for p, grp in nb_stats.groupby("Procesos"):
    g = grp.sort_values("Grid_Size")
    plt.plot(g["Grid_Size"], g["Eficiencia_nonblocking"], marker="o",
             label=f"{p} procesos")
plt.xlabel("Grid_Size")
plt.ylabel("Eficiencia")
plt.title("NON-BLOCKING - Eficiencia paralela")
plt.legend()
plt.tight_layout()
plt.savefig("nonblocking_eficiencia.png")

print("\nListo. Se generaron los PNG de blocking y non-blocking.")
