from kaggle.api.kaggle_api_extended import KaggleApi
import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Configurar API de Kaggle
api = KaggleApi()
api.set_config_value('username', os.getenv('KAGGLE_USERNAME'))
api.set_config_value('key', os.getenv('KAGGLE_API_TOKEN'))

dataset_handle = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"

print("🔍 Escaneando la estructura de la 'carnita'...")

try:
    files_response = api.dataset_list_files(dataset_handle)
    files_list = [f.name for f in files_response.files]

    # 1. Vamos a ver los archivos de los usuarios con más detalle
    user_files = [f for f in files_list if 'notebook/users/' in f]

    print(f"\n📂 Archivos detectados en la sección de Usuarios ({len(user_files)}):")
    for f in user_files[:20]: # Vemos los primeros 20 para entender el patrón
        print(f"  📄 {f}")

    # 2. ¿Hay alguna otra carpeta raíz que se nos escapó?
    roots = set([f.split('/')[0] for f in files_list])
    print(f"\n🌍 Carpetas raíz detectadas: {roots}")
    
    # 3. Mostrar todos los archivos para análisis completo
    print(f"\n📋 Lista completa de archivos ({len(files_list)}):")
    for f in files_list:
        print(f"  📄 {f}")

except Exception as e:
    print(f"❌ Error al acceder al dataset: {e}")
    print("💡 Verifica la conexión y las credenciales")