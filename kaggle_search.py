import os
from dotenv import load_dotenv
from kaggle.api.kaggle_api_extended import KaggleApi

# Cargar variables de entorno desde archivo .env
load_dotenv()

# 1. Configurar la API
api = KaggleApi()
username = os.getenv('KAGGLE_USERNAME')
api_token = os.getenv('KAGGLE_API_TOKEN')

if not username or not api_token:
    print("❌ Error: Configura tus credenciales en el archivo .env")
    print("Archivo .env debe contener:")
    print("KAGGLE_USERNAME=tu_usuario")
    print("KAGGLE_API_TOKEN=tu_token")
    exit(1)

api.set_config_value('username', username)
api.set_config_value('key', api_token)
print(f"✅ API configurada correctamente para usuario: {username}")

def buscar_tesoros(query):
    print(f"\n--- Buscando: '{query}' ---")
    datasets = api.dataset_list(search=query)
    
    # Filtrar solo los que tienen Usability > 7.0 y ordenar por votos
    resultados = [ds for ds in datasets if ds.usability_rating >= 0.7]
    resultados.sort(key=lambda x: x.vote_count, reverse=True)

    print(f"{'Ref (Nombre para bajar)':<50} | {'Utility':<8} | {'Votos':<6} | {'Tamaño (MB)'}")
    print("-" * 90)
    
    for ds in resultados:
        # Convertir bytes a MB
        size_mb = round(ds.total_bytes / (1024*1024), 1) if ds.total_bytes else 0
        print(f"{ds.ref:<50} | {ds.usability_rating:<8.2f} | {ds.vote_count:<6} | {size_mb} MB")

# Probamos con los dos términos clave
buscar_tesoros("face anti-spoofing")
buscar_tesoros("liveness detection")