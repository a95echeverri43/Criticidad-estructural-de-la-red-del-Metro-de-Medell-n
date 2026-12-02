"""
Criticidad estructural de la red del Metro de Medellín
(líneas A, B, T y cables H, M, J, K, L, P) con PageRank, Random Walk
y simulación de cierres de estaciones.

Uso:  python metro_pagerank.py
Requiere: numpy, scipy, networkx, matplotlib, pandas
Entradas: edges.csv, stations.csv   Salidas: carpeta results/
"""
import os
import numpy as np
import pandas as pd
import networkx as nx
from itertools import combinations
from scipy.stats import kendalltau, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = 0.85            # factor de amortiguación
SEED = 42
os.makedirs("results", exist_ok=True)

# ----------------------------------------------------------------------
# 1. Grafo
# ----------------------------------------------------------------------
edges = pd.read_csv("edges.csv")
stations = pd.read_csv("stations.csv")

TRONCALES = {"A", "B", "T"}
CABLES = {"H", "M", "J", "K", "L", "P"}
CONFIGS = {
    "W1 pesos iguales": lambda l: 1.0,
    "W2 troncales x2": lambda l: 2.0 if l in TRONCALES else 1.0,
    "W3 cables x2": lambda l: 2.0 if l in CABLES else 1.0,
}


def build_graph(weight_fn):
    G = nx.Graph()
    for r in edges.itertuples():
        G.add_edge(r.origen, r.destino, linea=r.linea, weight=weight_fn(r.linea))
    return G


def transition_matrix(G, nodes):
    """P = D^-1 A (ponderada). Filas sin salida -> uniforme (nodos aislados)."""
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    n = len(nodes)
    s = A.sum(axis=1)
    P = np.zeros_like(A)
    for i in range(n):
        P[i] = A[i] / s[i] if s[i] > 0 else np.full(n, 1.0 / n)
    return P


def pagerank_power(P, d=D, tol=1e-13, max_iter=10000):
    """Método de las potencias sobre G = d*P + (1-d)/n * 11^T."""
    n = P.shape[0]
    pi = np.full(n, 1.0 / n)
    for it in range(1, max_iter + 1):
        new = d * pi @ P + (1 - d) / n
        if np.abs(new - pi).sum() < tol:
            return new, it
        pi = new
    return pi, max_iter


G = build_graph(CONFIGS["W1 pesos iguales"])
nodes = sorted(G.nodes())
idx = {s: i for i, s in enumerate(nodes)}
n = len(nodes)
print(f"Grafo: {n} estaciones, {G.number_of_edges()} conexiones")
print(f"Conexo: {nx.is_connected(G)} | Es árbol: {nx.is_tree(G)} | "
      f"Bipartito (periódico): {nx.is_bipartite(G)}")

# ----------------------------------------------------------------------
# 2. Modelo y verificación
# ----------------------------------------------------------------------
P = transition_matrix(G, nodes)
print("\n[Verificación 1] Filas de P suman 1:", np.allclose(P.sum(axis=1), 1.0))

# 2a. Sin amortiguación el método de las potencias NO converge (periodo 2)
pi = np.zeros(n)
pi[idx["Niquía"]] = 1.0
for _ in range(1000):
    prev, pi = pi, pi @ P
print("[Periodicidad] ||pi_1001 - pi_1000||_1 sin damping =",
      round(float(np.abs(pi - prev).sum()), 6))

# 2b. Distribución estacionaria teórica (solo grafo sin damping): grado/2|E|
deg = np.array([G.degree(s) for s in nodes], dtype=float)
pi_deg = deg / deg.sum()

# 2c. PageRank propio vs. networkx
pr_own, iters = pagerank_power(P)
pr_nx = nx.pagerank(G, alpha=D, weight="weight", tol=1e-12, max_iter=1000)
pr_nx = np.array([pr_nx[s] for s in nodes])
print(f"[Verificación 2] PageRank propio converge en {iters} iteraciones; "
      f"suma={pr_own.sum():.12f}; max|propio-networkx|={np.abs(pr_own - pr_nx).max():.2e}")

# 2d. Caso calculable a mano: camino de 4 nodos
H = nx.path_graph(4)
P4 = transition_matrix(H, list(H.nodes()))
pr4, _ = pagerank_power(P4)
a, b = 10 / 57, 37 / 114
print("[Verificación 3] Camino de 4 nodos: calculado =",
      np.round(pr4, 6), "| a mano =", np.round([a, b, b, a], 6),
      "| coincide:", np.allclose(pr4, [a, b, b, a]))

# 2e. Simulación de Random Walk con teletransportación
rng = np.random.default_rng(SEED)
N_STEPS = 1_000_000
neigh = [np.flatnonzero(P[i]) for i in range(n)]
probs = [P[i][neigh[i]] for i in range(n)]
visits = np.zeros(n)
cur = rng.integers(n)
checkpoints = [10**k for k in range(2, 7)]
err_curve = []
u = rng.random(N_STEPS)
for t in range(1, N_STEPS + 1):
    if u[t - 1] > D:                       # teletransportación (prob. 1-d)
        cur = rng.integers(n)
    else:
        cur = rng.choice(neigh[cur], p=probs[cur])
    visits[cur] += 1
    if t in checkpoints:
        err_curve.append((t, np.abs(visits / t - pr_own).sum()))
freq = visits / N_STEPS
print(f"[Verificación 4] Random Walk con {N_STEPS:,} pasos: "
      f"error L1={np.abs(freq - pr_own).sum():.4f}, "
      f"max error abs={np.abs(freq - pr_own).max():.5f}")
print("   Error L1 por # de pasos:", [(t, round(e, 4)) for t, e in err_curve])

# ----------------------------------------------------------------------
# 3. Resultados: ranking
# ----------------------------------------------------------------------
bet = nx.betweenness_centrality(G, weight=None)
bet = np.array([bet[s] for s in nodes])
rank = pd.DataFrame({
    "estacion": nodes,
    "lineas": [stations.set_index("estacion").loc[s, "lineas"] for s in nodes],
    "grado": deg.astype(int),
    "grado_normalizado": pi_deg,
    "pagerank": pr_own,
    "intermediacion": bet,
}).sort_values("pagerank", ascending=False).reset_index(drop=True)
rank["posicion_pagerank"] = rank.index + 1
rank.to_csv("results/ranking_W1.csv", index=False, encoding="utf-8")
print("\nTop 10 PageRank (W1):")
print(rank.head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\nSpearman PageRank vs grado:", round(spearmanr(pr_own, deg)[0], 4),
      "| PageRank vs intermediación:", round(spearmanr(pr_own, bet)[0], 4))

# ----------------------------------------------------------------------
# 4. Sensibilidad a los pesos
# ----------------------------------------------------------------------
prs = {}
for name, fn in CONFIGS.items():
    Gk = build_graph(fn)
    pk, _ = pagerank_power(transition_matrix(Gk, nodes))
    prs[name] = pk
sens = pd.DataFrame({"estacion": nodes, **{k: v for k, v in prs.items()}})
sens.to_csv("results/sensibilidad_pesos.csv", index=False, encoding="utf-8")
names = list(CONFIGS)
print("\nSensibilidad (top-5 por configuración):")
for k in names:
    top = [nodes[i] for i in np.argsort(-prs[k])[:5]]
    print(f"  {k}: {top}")
for k1, k2 in combinations(names, 2):
    print(f"  Spearman {k1} vs {k2}: {spearmanr(prs[k1], prs[k2])[0]:.4f}")

# ----------------------------------------------------------------------
# 5. Escenarios de cierre (una estación a la vez, pesos W1)
# ----------------------------------------------------------------------
total_pairs = n * (n - 1) // 2
rows = []
for s in nodes:
    H2 = G.copy()
    H2.remove_node(s)
    rem = sorted(H2.nodes())
    comps = [len(c) for c in nx.connected_components(H2)]
    conn_pairs = sum(c * (c - 1) // 2 for c in comps)
    pairs_total_rem = len(rem) * (len(rem) - 1) // 2
    new_pr, _ = pagerank_power(transition_matrix(H2, rem))
    old_pr = np.array([pr_own[idx[x]] for x in rem])
    old_pr = old_pr / old_pr.sum()                 # reescalado a las restantes
    tau = kendalltau(old_pr, new_pr)[0]
    delta = new_pr - old_pr
    j = int(np.argmax(delta))
    old_rank = {x: r for r, x in enumerate(np.array(rem)[np.argsort(-old_pr)])}
    new_rank = {x: r for r, x in enumerate(np.array(rem)[np.argsort(-new_pr)])}
    max_shift = max(abs(old_rank[x] - new_rank[x]) for x in rem)
    rows.append({
        "estacion_cerrada": s,
        "pagerank_original": pr_own[idx[s]],
        "componentes": len(comps),
        "mayor_componente": max(comps),
        "pares_desconectados_%": 100 * (1 - conn_pairs / pairs_total_rem),
        "kendall_tau": tau,
        "max_cambio_posicion": max_shift,
        "estacion_que_mas_gana": rem[j],
        "ganancia_pagerank": delta[j],
    })
scen = pd.DataFrame(rows).sort_values("pares_desconectados_%", ascending=False)
scen.to_csv("results/escenarios_cierre.csv", index=False, encoding="utf-8")
print("\nEscenarios de cierre (ordenados por % de pares desconectados):")
print(scen.head(12).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("...")
print(scen.tail(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("Cierres que NO desconectan la red:",
      int((scen["componentes"] == 1).sum()), "de", len(scen))

# ----------------------------------------------------------------------
# 6. Figuras
# ----------------------------------------------------------------------
# Posiciones aproximadas tomadas del mapa oficial (x, y en píxeles del mapa)
XY = {
    "Niquía": (462, 253), "Bello": (462, 325), "Madera": (462, 393),
    "Acevedo": (462, 450), "Tricentenario": (462, 525), "Caribe": (462, 600),
    "Universidad": (510, 658), "Hospital": (570, 707), "Prado": (562, 758),
    "Parque Berrío": (562, 810), "San Antonio": (565, 920),
    "Alpujarra": (562, 980), "Exposiciones": (562, 1050),
    "Industriales": (537, 1105), "Poblado": (562, 1190),
    "Aguacatala": (562, 1275), "Ayurá": (562, 1333), "Envigado": (562, 1400),
    "Itagüí": (562, 1470), "Sabaneta": (562, 1525), "La Estrella": (562, 1590),
    "Cisneros": (513, 920), "Suramericana": (452, 920), "Estadio": (388, 920),
    "Floresta": (325, 915), "Santa Lucía": (265, 912), "San Javier": (219, 915),
    "Juan XXIII": (219, 845), "Vallejuelos": (219, 790), "La Aurora": (219, 705),
    "San José": (686, 912), "Pabellón del Agua EPM": (738, 905),
    "Bicentenario": (783, 905), "Buenos Aires": (810, 905),
    "Miraflores": (858, 900), "Loyola": (897, 900),
    "Alejandro Echavarría": (945, 900), "Oriente": (1005, 900),
    "Las Torres": (1040, 850), "Villa Sierra": (1080, 840),
    "El Pinal": (900, 860), "Trece de Noviembre": (935, 810),
    "Andalucía": (550, 465), "Popular": (632, 457), "Santo Domingo": (737, 455),
    "Arví": (1025, 443), "SENA": (392, 463), "Doce de Octubre": (304, 462),
    "El Progreso": (222, 462),
}
COLORES = {"A": "#1f5fbf", "B": "#f28c1e", "T": "#2ca02c", "H": "#e8479c",
           "M": "#7b3fa0", "J": "#e8c600", "K": "#9bd23c", "L": "#8b5a1b",
           "P": "#e0242b"}
pos = {s: (x, -y) for s, (x, y) in XY.items()}

fig, ax = plt.subplots(figsize=(15, 7.4))
for u_, v_, dta in G.edges(data=True):
    ax.plot([pos[u_][0], pos[v_][0]], [pos[u_][1], pos[v_][1]],
            color=COLORES[dta["linea"]], lw=3.5, zorder=1, solid_capstyle="round")
sizes = 50 + 3500 * pr_own
ax.scatter([pos[s][0] for s in nodes], [pos[s][1] for s in nodes],
           s=sizes, c="white", edgecolors="black", linewidths=1.2, zorder=2)
top5 = set(rank.head(5)["estacion"])
HORIZ = {"B", "T", "P", "K", "L"}
VERT = {"A", "J"}
order_h = {}
for s in nodes:
    ls = set(stations.set_index("estacion").loc[s, "lineas"].split("-"))
    bold = s in top5
    fs = 8.5 if bold else 7
    fw = "bold" if bold else "normal"
    if s == "Las Torres":                             # ajustes para evitar solapamientos
        ax.annotate(s, pos[s], xytext=(6, -16), textcoords="offset points",
                    ha="left", va="top", fontsize=fs, fontweight=fw)
    elif s == "San Javier":
        ax.annotate(s, pos[s], xytext=(-10, -16), textcoords="offset points",
                    ha="right", va="top", fontsize=9, fontweight="bold", zorder=4)
    elif s == "Acevedo":
        ax.annotate(s, pos[s], xytext=(-12, -14), textcoords="offset points",
                    ha="right", va="top", fontsize=9, fontweight="bold", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    elif ls == {"J"}:
        ax.annotate(s, pos[s], xytext=(-9, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=fs, fontweight=fw)
    elif len(ls) > 1:                                 # estaciones de transferencia
        off, ha_ = ((-14, 12), "right") if s == "Acevedo" else ((0, 16), "center")
        ax.annotate(s, pos[s], xytext=off, textcoords="offset points",
                    fontsize=9, fontweight="bold", ha=ha_, zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    elif ls <= HORIZ:                                 # tramos horizontales
        k = order_h.setdefault(frozenset(ls), 0)
        order_h[frozenset(ls)] = k + 1
        if k % 2 == 0 and s != "Alejandro Echavarría":
            ax.annotate(s, pos[s], xytext=(2, 9), textcoords="offset points",
                        rotation=55, ha="left", va="bottom", fontsize=fs, fontweight=fw)
        else:
            ax.annotate(s, pos[s], xytext=(-2, -9), textcoords="offset points",
                        rotation=55, ha="right", va="top", fontsize=fs, fontweight=fw)
    else:                                             # tramos verticales y cables H, M
        ax.annotate(s, pos[s], xytext=(9, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=fs, fontweight=fw)
handles = [plt.Line2D([0], [0], color=c, lw=3, label=f"Línea {l}")
           for l, c in COLORES.items()]
ax.legend(handles=handles, loc="lower right", fontsize=8, ncol=3, frameon=False)
ax.set_title("Red del Metro de Medellín: tamaño del nodo ∝ PageRank (d = 0,85)",
             fontsize=11)
ax.axis("off")
ax.set_xlim(60, 1180)
plt.tight_layout()
plt.savefig("results/fig1_grafo_pagerank.png", dpi=200)
plt.close()

fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
axs[0].scatter(pr_own, freq, s=18)
lim = [0, max(pr_own.max(), freq.max()) * 1.05]
axs[0].plot(lim, lim, "k--", lw=1)
axs[0].set_xlabel("PageRank teórico (método de las potencias)")
axs[0].set_ylabel(f"Frecuencia simulada ({N_STEPS:,} pasos)")
axs[0].set_title("Random Walk vs. teoría", fontsize=9)
ts, es = zip(*err_curve)
axs[1].loglog(ts, es, "o-")
axs[1].set_xlabel("Pasos de la simulación")
axs[1].set_ylabel("Error L1")
axs[1].set_title("Convergencia", fontsize=9)
axs[1].grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/fig2_simulacion.png", dpi=200)
plt.close()

fig, ax = plt.subplots(figsize=(9, 3.8))
sc = scen.sort_values("pares_desconectados_%", ascending=False).head(15)
ax.bar(sc["estacion_cerrada"], sc["pares_desconectados_%"], color="#c0392b")
ax.set_ylabel("% de pares de estaciones\nque quedan desconectados")
ax.set_title("Impacto del cierre de una estación (15 más críticas)", fontsize=9)
plt.xticks(rotation=55, ha="right", fontsize=7)
plt.tight_layout()
plt.savefig("results/fig3_cierres.png", dpi=200)
plt.close()
print("\nFiguras y tablas guardadas en results/")
