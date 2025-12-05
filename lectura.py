import os
import pandas as pd

def cargar_senales(ruta):
    """
    Lee los ficheros .txt de las rutas indicadas y devuelve un diccionario
    con la estructura {senal: {experimento: DataFrame}}.
    """
    senales_dict = {}

    for fichero in os.listdir(ruta):
        if fichero.endswith(".txt"):
            nombre, _ = os.path.splitext(fichero)
            senal, experimento = nombre.rsplit("_", 1)
            path = os.path.join(ruta, fichero)

            df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
            df.columns = ["tiempo", "valor"]

            if senal not in senales_dict:
                senales_dict[senal] = {}

            senales_dict[senal][experimento] = df

    return senales_dict
