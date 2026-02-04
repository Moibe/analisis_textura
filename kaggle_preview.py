from kaggle.api.kaggle_api_extended import KaggleApi
from collections import Counter
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Configurar API de Kaggle
api = KaggleApi()
api.set_config_value('username', os.getenv('KAGGLE_USERNAME'))
api.set_config_value('key', os.getenv('KAGGLE_API_TOKEN'))

dataset_handle = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"
print("🔍 Escaneando estructura completa...")

try:
    files_response = api.dataset_list_files(dataset_handle)
    files_list = [f.name for f in files_response.files]

    # 1. Contar cuántos archivos hay por cada carpeta de primer nivel
    folder_counts = Counter()
    for f in files_list:
        parts = f.split('/')
        folder_counts[parts[0]] += 1

    print("\n--- Conteo de archivos por carpeta raíz ---")
    for folder, count in folder_counts.items():
        print(f"📁 {folder}: {count} archivos")

    # 2. Si todo está en 'notebook', vamos a ver el segundo nivel
    if 'notebook' in folder_counts:
        subfolder_counts = Counter()
        for f in files_list:
            if f.startswith('notebook/'):
                parts = f.split('/')
                if len(parts) > 2:
                    subfolder_counts[parts[1]] += 1
        
        print("\n--- Conteo dentro de 'notebook/' ---")
        for sub, count in subfolder_counts.items():
            print(f"  📂 {sub}: {count} archivos")

    # 3. Mostrar algunos ejemplos de archivos
    print("\n--- Ejemplos de archivos ---")
    for i, f in enumerate(files_list[:10]):
        print(f"📄 {f}")
        
except Exception as e:
    print(f"❌ Error al acceder al dataset: {e}")
    print("💡 Verifica la conexión y el nombre del dataset")