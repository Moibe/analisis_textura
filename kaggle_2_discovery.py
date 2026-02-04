from kaggle.api.kaggle_api_extended import KaggleApi
import os
import pandas as pd
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Configurar API de Kaggle
api = KaggleApi()
api.authenticate()

dataset_handle = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"
csv_mapa = "notebook/stat/exps_stat2.csv"
output_path = "./metadata_muestreo"

print("🔍 Descargando el mapa de secuencia para análisis...")

try:
    # 1. Descargar el CSV que parece tener el orden de los ataques
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    
    api.dataset_download_file(dataset_handle, csv_mapa, path=output_path)
    
    # 2. Leer y analizar la estructura
    df = pd.read_csv(os.path.join(output_path, "exps_stat2.csv"))
    
    print(f"\n✅ Mapa cargado. Total de experimentos registrados: {len(df)}")
    print("\n--- Estructura del Mapa ---")
    print(df.head(10))
    
    # 3. Contar cuántos hay de cada tipo para nuestro muestreo
    print("\n--- Distribución de ataques en el dataset ---")
    print(df['exp'].value_counts())

except Exception as e:
    print(f"❌ Error al analizar el mapa: {e}")