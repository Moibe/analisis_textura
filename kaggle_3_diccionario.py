from kaggle.api.kaggle_api_extended import KaggleApi
import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
api = KaggleApi()
api.authenticate()

dataset_handle = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"
path_users = "notebook/stat/users_count.csv"
path_exps = "notebook/stat/exps_stat2.csv"

# Descargamos ambos para cruzarlos
api.dataset_download_file(dataset_handle, path_users, path='./metadata')
api.dataset_download_file(dataset_handle, path_exps, path='./metadata')

df_users = pd.read_csv('./metadata/users_count.csv')
df_exps = pd.read_csv('./metadata/exps_stat2.csv')

print("--- Análisis de Usuarios en la 'Carnita' ---")
print(f"Total de usuarios en el mapa: {len(df_users)}")
print(df_users.head(10))

# Calculamos dónde empieza cada usuario en el mapa global
df_users['offset_inicio'] = df_users['count'].cumsum().shift(1).fillna(0).astype(int)
print("\n--- Mapa de Ubicación (Offsets) ---")
# Esto nos dice en qué fila del CSV 'exps_stat2' empieza cada video
print(df_users[df_users['user'].isin(['user026', 'user027', 'user028'])])