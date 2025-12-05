import numpy as np
import pandas as pd
import pywt
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler


TECNICA_MAP = {
    "DFT": "dft",
    "Haar DWT": "haar",
    "Daubechies DWT": "db4",
}


def escalar_senales(senales_dict, tipo="robust"):
    """
    Aplica el escalado seleccionado a todas las señales y experimentos.
    
    Parámetros:
    - senales_dict: diccionario {senal: {experimento: DataFrame}}
    - tipo: 'robust', 'standard' o 'minmax'
    
    Devuelve:
    - senales_dict escalado (modificado in-place)
    """
    # --- Seleccionar el scaler según el tipo ---
    if tipo == "robust":
        scaler_cls = RobustScaler
    elif tipo == "standard":
        scaler_cls = StandardScaler
    elif tipo == "minmax":
        scaler_cls = MinMaxScaler
    else:
        raise ValueError(f"Tipo de escalado no reconocido: {tipo}")

    # --- Iterar sobre cada señal y experimento ---
    for senal, exps in senales_dict.items():
        for exp_id, df in exps.items():
            scaler = scaler_cls()
            df["valor"] = scaler.fit_transform(df[["valor"]])

    return senales_dict


def normalizar_filas(X):
    """
    Centra cada fila en media cero y normaliza a norma 1.
    Devuelve la matriz transformada.
    """
    X_centered = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(X_centered, axis=1, keepdims=True)
    norms[norms == 0] = 1  # evitar división por cero
    X_norm = X_centered / norms
    return np.nan_to_num(X_norm)


def normalizar_senales(senales_dict):
    """
    Aplica normalización fila a fila sobre cada DataFrame en senales_dict.
    """
    for senal, exps in senales_dict.items():
        for exp_id, df in exps.items():
            # --- convertir columna 'valor' a matriz 2D (una fila) ---
            valores = df["valor"].values.reshape(1, -1)
            valores_norm = normalizar_filas(valores)
            df["valor"] = valores_norm.flatten()
    return senales_dict


def reducir_senales(senales_dict, tecnica, nivel):
    """
    Aplica reducción de dimensionalidad a todas las señales y experimentos.
    
    Parámetros:
    - senales_dict: diccionario {senal: {experimento: DataFrame}}
    - tecnica: 'DFT', 'haar', 'db4'
    - nivel: nivel de descomposición (para DWT) o tamaño de coeficientes (para DFT)
    
    Devuelve:
    - series_reducidas_dict: {senal: {experimento: DataFrame reducido}}
    """

    tecnica_mapped = TECNICA_MAP.get(tecnica)
    if tecnica_mapped is None:
        raise ValueError(f"Técnica no reconocida: {tecnica}")
    
    series_reducidas_dict = {}

    for senal, exps in senales_dict.items():
        series_reducidas_dict[senal] = {}
        for exp_id, df in exps.items():
            signal = df["valor"].dropna().values

            if tecnica_mapped == "haar":
                coeffs = pywt.wavedec(signal, 'haar', level=nivel)
                cA = coeffs[0]
                df_red = pd.DataFrame({
                    "tiempo_reducido": np.arange(len(cA)),
                    "valor_reducido": cA
                })
                series_reducidas_dict[senal][exp_id] = df_red

            elif tecnica_mapped == "db4":
                coeffs = pywt.wavedec(signal, 'db4', level=nivel)
                cA = coeffs[0]
                df_red = pd.DataFrame({
                    "tiempo_reducido": np.arange(len(cA)),
                    "valor_reducido": cA
                })
                series_reducidas_dict[senal][exp_id] = df_red

            elif tecnica_mapped == "dft":
                dft = np.fft.fft(signal)
                dft_real = np.real(dft[:nivel])
                df_red = pd.DataFrame({
                    "tiempo_reducido": np.arange(len(dft_real)),
                    "valor_reducido": dft_real
                })
                series_reducidas_dict[senal][exp_id] = df_red

            else:
                raise ValueError(f"Técnica de reducción no reconocida: {tecnica}")

    return series_reducidas_dict

