import zipfile
import os

# --- RUTAS MOI ---
archivo_zip = "./check_carnita/user026.mp4.zip"
carpeta_destino = "./check_carnita"

print("📦 Descomprimiendo la 'carnita del dataset'...")

try:
    if os.path.exists(archivo_zip):
        with zipfile.ZipFile(archivo_zip, 'r') as zip_ref:
            # Extraemos todo en la misma carpeta
            zip_ref.extractall(carpeta_destino)
            
            # Listamos qué salió de ahí
            archivos_extraidos = zip_ref.namelist()
            print(f"✅ Extraído con éxito: {archivos_extraidos}")
            
            # Verificamos el tamaño del MP4 real
            for archivo in archivos_extraidos:
                if archivo.endswith('.mp4'):
                    ruta_mp4 = os.path.join(carpeta_destino, archivo)
                    peso_real = os.path.getsize(ruta_mp4) / (1024**2)
                    print(f"⚖️ Peso real del video: {peso_real:.2f} MB")
    else:
        print(f"❌ No encontré el archivo {archivo_zip}")

except Exception as e:
    print(f"❌ Error al descomprimir: {e}")