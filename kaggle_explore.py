import kagglehub
from kaggle.api.kaggle_api_extended import KaggleApi
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Configurar API de Kaggle
api = KaggleApi()
api.set_config_value('username', os.getenv('KAGGLE_USERNAME'))
api.set_config_value('key', os.getenv('KAGGLE_API_TOKEN'))

# 1. Definimos el dataset
dataset_handle = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"
print(f"🔍 Explorando dataset: {dataset_handle}")

# 2. Listamos los archivos para ver la estructura (esto no baja los datos)
try:
    files_response = api.dataset_list_files(dataset_handle)
    files = files_response.files  # Acceder a la lista de archivos
    
    print(f"📁 Se encontraron {len(files)} archivos.")
    print(f"📋 Primeros 20 archivos:")
    print("-" * 50)
    
    for i, f in enumerate(files[:20]):
        # Algunos archivos pueden no tener size, usar total_bytes o solo mostrar el nombre
        try:
            size_mb = round(f.totalBytes / (1024*1024), 2) if hasattr(f, 'totalBytes') and f.totalBytes else 0
            print(f"📄 {f.name} ({size_mb} MB)")
        except:
            print(f"📄 {f.name}")
        
    if len(files) > 20:
        print(f"... y {len(files) - 20} archivos más")
        
except Exception as e:
    print(f"❌ Error al acceder al dataset: {e}")
    print("💡 Verifica que el nombre del dataset sea correcto")