import numpy as np
import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn_extra.cluster import KMedoids
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, dendrogram


def construir_X(series_reducidas_dict):
    """
    Construye matriz X y etiquetas para el único método de reducción aplicado.
    """
    # Longitud máxima temporal
    max_len = max(
        df.shape[0]
        for exps in series_reducidas_dict.values()
        for df in exps.values()
    )

    X, labels = [], []
    for senal, exps in series_reducidas_dict.items():
        for exp_id, df in exps.items():
            arr = df["valor_reducido"].values

            if len(arr) < max_len:
                arr = np.pad(arr, (0, max_len - len(arr)), mode="edge")

            X.append(arr)
            labels.append(f"{senal}_{exp_id}")

    return np.vstack(X), labels


def clasificar(X, labels, algoritmo, ruta_entrada, ruta_salida, config,
                   k=None, linkage_method="ward", corr_thr=None):
    """
    Ejecuta clustering con el algoritmo seleccionado.
    Guarda métricas, gráficos y copia los .txt originales agrupados por cluster.

    Parámetros:
    - X: matriz de datos ya preprocesados
    - labels: etiquetas originales (senal_exp_id)
    - algoritmo: 'kmeans', 'kmedoids', 'hierarchical', 'bwk'
    - ruta_salida: carpeta donde guardar resultados
    - senales_dict: diccionario con {"df":..., "ruta":...} por señal/experimento
    - k: número de clusters (para kmeans/kmedoids/hierarchical)
    - linkage_method: método de enlace para jerárquico
    - corr_thr: umbral de correlación para BWK
    """
    os.makedirs(ruta_salida, exist_ok=True)

    # --- Selección de algoritmo ---
    if algoritmo == "kmeans":
        modelo = KMeans(n_clusters=k, random_state=42)
        y_pred = modelo.fit_predict(X)
        inertia = modelo.inertia_
        silhouette = silhouette_score(X, y_pred)
        centroids = modelo.cluster_centers_
        centroid_distances = cdist(centroids, centroids)

    elif algoritmo == "kmedoids":
        modelo = KMedoids(n_clusters=k, random_state=42)
        y_pred = modelo.fit_predict(X)
        inertia = None
        silhouette = silhouette_score(X, y_pred)
        centroids = modelo.cluster_centers_
        centroid_distances = cdist(centroids, centroids)

    elif algoritmo == "hierarchical":
        modelo = AgglomerativeClustering(
            n_clusters=k,
            linkage=linkage_method,
            metric="euclidean"
        )
        y_pred = modelo.fit_predict(X)
        inertia = None
        silhouette = silhouette_score(X, y_pred)
        centroids = None
        centroid_distances = None

    elif algoritmo == "bwk":
        # --- Batchelor-Wilkins con umbral corr_thr ---
        labels_pred = np.full(X.shape[0], -1)
        centroids, cluster_points = [], []
        for i, x in enumerate(X):
            if len(centroids) == 0:
                centroids.append(x)
                cluster_points.append([i])
                labels_pred[i] = 0
            else:
                corrs = np.dot(np.array(centroids), x)
                cid = np.argmax(corrs)
                if corrs[cid] >= corr_thr:
                    cluster_points[cid].append(i)
                    labels_pred[i] = cid
                    c = X[cluster_points[cid]].mean(axis=0)
                    n = np.linalg.norm(c)
                    centroids[cid] = c if n == 0 else c / n
                else:
                    new_id = len(centroids)
                    centroids.append(x)
                    cluster_points.append([i])
                    labels_pred[i] = new_id
        y_pred = labels_pred
        k = len(centroids)
        inertia = None
        silhouette = silhouette_score(X, y_pred) if len(np.unique(y_pred)) > 1 else np.nan
        centroid_distances = cdist(centroids, centroids)

    else:
        raise ValueError(f"Algoritmo no reconocido: {algoritmo}")

    # --- Estadísticas por cluster ---
    cluster_stats = {}
    for cluster_id in np.unique(y_pred):
        cluster_points = X[y_pred == cluster_id]
        if cluster_points.shape[0] == 0:
            continue
        if centroids is not None and algoritmo in ["kmeans", "kmedoids"]:
            dists = np.linalg.norm(cluster_points - centroids[cluster_id], axis=1)
        else:
            centroid = cluster_points.mean(axis=0)
            dists = np.linalg.norm(cluster_points - centroid, axis=1)
        var_interna = np.var(dists)
        cluster_stats[cluster_id] = {
            "n_puntos": cluster_points.shape[0],
            "varianza_interna": var_interna
        }

    # --- Guardar métricas ---
    resultados_path = os.path.join(ruta_salida, "resultados.txt")
    with open(resultados_path, "w") as f:
        f.write(f"Algoritmo: {algoritmo}\n")
        f.write(f"k: {k}\n")
        if inertia is not None:
            f.write(f"Inercia: {inertia:.3f}\n")
        f.write(f"Silueta: {silhouette:.3f}\n\n")
        for cid, stats in cluster_stats.items():
            f.write(f"Cluster {cid}: {stats['n_puntos']} instancias, "
                    f"Varianza interna={stats['varianza_interna']:.3f}\n")

    # --- Gráficos ---
    # No se puede dibujar la inercia ni la silueta porque solo se usa un k

    if algoritmo == "hierarchical":
        fig, ax = plt.subplots(figsize=(8, 6))
        Z = linkage(X, method=linkage_method, metric="euclidean")
        dendrogram(Z, ax=ax)
        ax.set_title(f"Dendrograma ({linkage_method})")
        ax.set_xlabel("Instancias")
        ax.set_ylabel("Distancia")
        fig.tight_layout()
        fig.savefig(os.path.join(ruta_salida, "metricas.png"))
        plt.close(fig)

    elif algoritmo == "bwk":
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(centroid_distances, cmap="viridis")
        ax.set_title("Distancias entre centroides")
        fig.colorbar(ax.images[0], ax=ax, label="Distancia")
        fig.tight_layout()
        fig.savefig(os.path.join(ruta_salida, "metricas.png"))
        plt.close(fig)

    
    # --- Crear carpetas y copiar .txt originales ---
    for cid in np.unique(y_pred):
        cluster_dir = os.path.join(ruta_salida, f"cluster_{cid}")
        os.makedirs(cluster_dir, exist_ok=True)

    for etiqueta, cluster_id in zip(labels, y_pred):
        senal, exp_id = etiqueta.split("_")[:2]
        nombre_fichero = f"{senal}_{exp_id}.txt"
        ruta_original = os.path.join(ruta_entrada, nombre_fichero)
        destino = os.path.join(ruta_salida, f"cluster_{cluster_id}", nombre_fichero)
        shutil.copy(ruta_original, destino)

    # --- Guardar resultados en txt ---
    resultados_path = os.path.join(ruta_salida, "resultados.txt")
    with open(resultados_path, "w") as f:
        f.write("=== Configuración del experimento ===\n")
        f.write(f"Señal: {config['senal']}\n")
        f.write(f"Algoritmo: {config['algoritmo']}\n")
        f.write(f"Reducción: {config['reduccion']} Nivel: {config['nivel']}\n")
        f.write(f"Métrica: {config['metrica']}\n")
        f.write(f"Normalización: {config['normalizacion']}\n")
        f.write(f"Escalado: {config['escalado']}\n")
        if config['algoritmo'] in ["kmeans", "kmedoids", "jerarquico"]:
            f.write(f"Clusters (k): {config['clusters_k']}\n")
        if config['algoritmo'] == "jerarquico":
            f.write(f"Linkage: {config['linkage']}\n")
        if config['algoritmo'] == "batchelor-wilkins":
            f.write(f"Correlación BWK: {config['corr_thr']}\n")
            n_clusters = len(np.unique(y_pred))
            f.write(f"Clusters generados: {n_clusters}\n")
        f.write("\n")

        f.write("=== Resultados del clustering ===\n")
        if inertia is not None:
            f.write(f"Inercia: {inertia:.3f}\n")
        f.write(f"Silueta: {silhouette:.3f}\n\n")

        for cid, stats in cluster_stats.items():
            f.write(f"Cluster {cid}: {stats['n_puntos']} instancias, "
                    f"Varianza interna={stats['varianza_interna']:.3f}\n")

    print(f"Resultados guardados en {ruta_salida}")

