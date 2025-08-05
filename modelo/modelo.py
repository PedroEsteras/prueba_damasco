import pandas as pd
import re, time
import numpy as np
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import jensenshannon
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
from sdv.evaluation.single_table import run_diagnostic
from sdv.evaluation.single_table import evaluate_quality
from sklearn.model_selection import train_test_split

def generar_datos_sinteticos(df: pd.DataFrame, instruccion: str) -> pd.DataFrame:
    """
    Genera datos sintéticos a partir de una instrucción y un DataFrame.

    Args:
        df (pd.DataFrame): La base de datos original cargada por el usuario.
        instruccion (str): Texto como "Generá 100 muestras más de plasma".

    Returns:
        pd.DataFrame: Un nuevo DataFrame con los datos sintéticos.
    """
    # Intentamos extraer la cantidad de muestras desde la instrucción
    match = re.search(r"(\d+)", instruccion)
    if not match:
        raise ValueError("No se pudo interpretar la cantidad de muestras de la instrucción.")

    n_muestras = int(match.group(1))

    # Verificamos si el DataFrame tiene suficientes filas para muestreo con reemplazo
    if df.empty:
        raise ValueError("La base de datos está vacía.")
    
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(df)

    # Entrenar CTGAN
    model = CTGANSynthesizer(epochs=100, metadata=metadata)
    synthesizer = model
    print(f"Time for cook")
    inicio = time.time()
    print(n_muestras)
    model.fit(df)
    fin = time.time()
    print(f"It is cooked. Tardo {fin-inicio}")
    # Generamos los datos sintéticos (simulación simple)
    synthetic_data = model.sample(n_muestras)
    synthetic_data["origen"] = "sintético"
    print(synthetic_data)

    return synthetic_data