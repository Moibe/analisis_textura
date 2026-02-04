from kaggle.api.kaggle_api_extended import KaggleApi
import os
from dotenv import load_dotenv

load_dotenv()
api = KaggleApi()
api.authenticate()

DATASET = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"

print("🔍 Escaneando TODO el dataset (fuera de la carpeta notebook)...")

try:
    files_response = api.dataset_list_files(DATASET)
    
    # Vamos a agrupar por carpetas para entender la jerarquía real
    carpetas = {}
    archivos_grandes = []

    for f in files_response.files:
        # Extraer la carpeta raíz
        parts = f.name.split('/')
        root_folder = parts[0] if len(parts) > 1 else "Raíz"
        
        carpetas[root_folder] = carpetas.get(root_folder, 0) + 1
        
        # Si el archivo pesa más de 50MB, es un candidato a ser "la carnita"
        bytes_size = getattr(f, 'totalBytes', getattr(f, 'size', 0))
        if bytes_size > 50 * 1024 * 1024:
            archivos_grandes.append((f.name, bytes_size / (1024**3)))

    print("\n--- Inventario de Carpetas ---")
    for folder, count in carpetas.items():
        print(f"📂 {folder}: {count} archivos")

    print("\n--- Archivos Pesados Detectados (>50MB) ---")
    if not archivos_grandes:
        print("Empty... 🤔 Esto es muy raro para un dataset de 338GB.")
    for name, size in archivos_grandes[:15]:
        print(f"📦 {name} | {size:.2f} GB")

except Exception as e:
    print(f"❌ Error: {e}")