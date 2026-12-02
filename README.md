# Criticidad estructural de la red del Metro de Medellín

Proyecto final de Lógica y Representación III. Modela las líneas A, B, T (tranvía) y los cables H, J, K, L, M y P como un grafo de 49 estaciones y 48 conexiones, calcula PageRank con el método de las potencias, verifica el modelo y simula el cierre de cada estación.

## Archivos

- `edges.csv`: conexiones directas entre estaciones (origen, destino, línea).
- `stations.csv`: estaciones, líneas a las que pertenecen y si son de transferencia.
- `metro_pagerank.py`: construcción del grafo, PageRank, verificaciones, simulación de Random Walk, escenarios de cierre y figuras.
- `simulacion_colapso.py`: simulación exploratoria de colapso en cadena (una estación cerrada sobrecarga a las demás; capacidad = (1 + α) × carga normal). Requiere solo `edges.csv`.
- `metro_pagerank.ipynb`: el mismo análisis dividido en celdas, incluido el colapso en cadena, listo para Google Colab o VS Code (crea los CSV si no existen).
- `results/`: tablas (CSV), figuras y la salida de consola de la última ejecución.

## Cómo reproducirlo

```bash
pip install numpy scipy networkx matplotlib pandas
python metro_pagerank.py
```

La semilla del generador aleatorio es fija (42), así que la simulación da siempre el mismo resultado.

## Fuente de los datos

Mapa oficial del Metro de Medellín (https://www.metrodemedellin.gov.co), consultado en noviembre de 2026. Se excluyen los buses BRT y la línea E (en construcción).

## Supuestos

- Grafo no dirigido; los transbordos son estaciones compartidas entre líneas.
- Pesos de las aristas: W1 = todos 1; W2 = troncales (A, B, T) con peso 2; W3 = cables con peso 2.
- Factor de amortiguación d = 0,85.

## Colapso en cadena (extensión exploratoria)

Carga de cada estación = su PageRank (demanda conservada). Capacidad = (1 + α) × carga normal, con α entre 0,05 y 1,0. Se cierra una estación, se recalcula el PageRank en la red restante y colapsan las que superan su capacidad, hasta que nadie más cae. La capacidad es un supuesto sin datos reales: los resultados son un análisis de sensibilidad, no una predicción.

```bash
python simulacion_colapso.py
```
