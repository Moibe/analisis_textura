from kaggle.api.kaggle_api_extended import KaggleApi
import os
from dotenv import load_dotenv

load_dotenv()
api = KaggleApi()
api.authenticate()

dataset_handle = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"
archivo_video = "notebook/users/user026.mp4"
destino = "./check_carnita"

if not os.path.exists(destino):
    os.makedirs(destino)

print(f"🚀 Bajando {archivo_video} (pesa solo 7.7 MB)...")

try:
    # Descargamos el archivo específico
    api.dataset_download_file(dataset_handle, archivo_video, path=destino)
    
    # El archivo baja como .zip por defecto en algunos comandos de la API, 
    # pero este comando debería bajar el .mp4 directo. 
    # Si ves un .zip en la carpeta, descomprímelo.
    
    print(f"✅ Descarga completada en: {destino}")
    
    # Verificamos el peso real en el disco
    ruta_final = os.path.join(destino, "user026.mp4")
    if os.path.exists(ruta_final):
        peso_real = os.path.getsize(ruta_final) / (1024**2)
        print(f"⚖️ Peso real en disco: {peso_real:.2f} MB")
    else:
        print("🤔 El archivo no aparece con el nombre esperado. Revisa la carpeta './check_carnita'")

except Exception as e:
    print(f"❌ Error al bajar: {e}")