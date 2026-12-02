"""
Simulación de colapso en cadena (cascada por sobrecarga) en la red del Metro de Medellín.

Modelo (supuestos, no validados con datos reales):
  1. Carga de cada estación = su PageRank (demanda total conservada = 1).
  2. Capacidad = (1 + alpha) x carga normal. alpha es la "tolerancia" a sobrecarga.
  3. Se cierra una estación inicial; la demanda se redistribuye (PageRank sobre la red restante).
  4. Toda estación cuya carga supere su capacidad colapsa; se repite hasta que nadie más colapsa.
Uso: python simulacion_colapso.py     (requiere edges.csv en la misma carpeta)
"""
import numpy as np, pandas as pd, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = 0.85
edges = pd.read_csv("edges.csv")
G = nx.Graph()
for r in edges.itertuples():
    G.add_edge(r.origen, r.destino)
nodes = sorted(G.nodes())
n = len(nodes)


def pagerank(H, d=D, tol=1e-13):
    """PageRank (teletransportación uniforme sobre las estaciones abiertas)."""
    ns = sorted(H.nodes())
    m = len(ns)
    A = nx.to_numpy_array(H, nodelist=ns)
    s = A.sum(axis=1)
    P = np.array([A[i] / s[i] if s[i] > 0 else np.full(m, 1.0 / m) for i in range(m)])
    pi = np.full(m, 1.0 / m)
    for _ in range(10000):
        new = d * pi @ P + (1 - d) / m
        if np.abs(new - pi).sum() < tol:
            break
        pi = new
    return dict(zip(ns, new))


base = pagerank(G)


def cascada(inicial, alpha):
    """Devuelve la lista de rondas de colapso (la ronda 0 es la estación inicial)."""
    caidas = {inicial}
    rondas = [[inicial]]
    while True:
        H = G.copy()
        H.remove_nodes_from(caidas)
        if H.number_of_nodes() == 0:
            break
        carga = pagerank(H)
        nuevas = [s for s in carga if carga[s] > (1 + alpha) * base[s]]
        if not nuevas:
            break
        rondas.append(nuevas)
        caidas.update(nuevas)
    return rondas


ALPHAS = [0.05, 0.10, 0.20, 0.30, 0.50, 1.00]
filas = []
for a in ALPHAS:
    for s in nodes:
        r = cascada(s, a)
        total = sum(len(x) for x in r)
        filas.append({"alpha": a, "inicial": s, "rondas": len(r) - 1, "colapsadas": total,
                      "pct_red": 100 * total / n})
df = pd.DataFrame(filas)
df.to_csv("results/cascada_resultados.csv", index=False, encoding="utf-8")

print("Resumen por tolerancia alpha (colapsadas = estaciones caídas incluida la inicial):")
res = df.groupby("alpha").agg(media=("colapsadas", "mean"), maximo=("colapsadas", "max"),
                              sin_propagacion=("colapsadas", lambda x: int((x == 1).sum())))
print(res.round(2).to_string())
print("\nPeor caso inicial por alpha:")
for a in ALPHAS:
    sub = df[df.alpha == a].sort_values("colapsadas", ascending=False).head(3)
    print(f"  alpha={a}: " + "; ".join(f"{r.inicial} ({r.colapsadas})" for r in sub.itertuples()))

print("\nDetalle por rondas, San Antonio y Acevedo:")
for a in (0.20, 0.50):
    for s in ("San Antonio", "Acevedo"):
        r = cascada(s, a)
        print(f"  alpha={a} inicial={s}: " + " | ".join(f"R{i}: {len(x)}" for i, x in enumerate(r)))

# Figura
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(res.index, res["media"], "o-", label="Promedio de los 49 cierres iniciales")
ax.plot(res.index, res["maximo"], "s--", label="Peor cierre inicial")
ax.set_xlabel("Tolerancia a la sobrecarga α (capacidad = (1+α) × carga normal)")
ax.set_ylabel("Estaciones colapsadas (de 49)")
ax.set_title("Colapso en cadena según la tolerancia", fontsize=10)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/fig4_cascada.png", dpi=200)
print("\nGuardado: results/cascada_resultados.csv y results/fig4_cascada.png")
