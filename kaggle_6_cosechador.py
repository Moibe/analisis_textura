import os
import zipfile
import cv2
import shutil
from kaggle.api.kaggle_api_extended import KaggleApi
from dotenv import load_dotenv

# --- CONFIGURACIÓN DE CREDENCIALES ---
load_dotenv()
api = KaggleApi()
api.authenticate()

# --- CONFIGURACIÓN DE RUTAS ---
DATASET_KAGGLE = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"
BASE_DIR = "dataset_pro_moi"
TEMP_DIR = "./temp_work" # Carpeta temporal para descargar y borrar

# Definimos las categorías y sus videos correspondientes
# Nota: Corregimos el rango para que sea user026, user027... user033
usuarios_reales = [f"notebook/users/user0{i}.mp4" for i in range(26, 34)]

TAREAS = {
    "Humano_Real": usuarios_reales,
    "Ataque_Mascara_3D": ["notebook/exps/mask3d.mp4"],
    "Ataque_Monitor": ["notebook/exps/monitor.mp4"],
    "Ataque_Papel_Recortado": ["notebook/exps/outline.mp4"]
}

def limpiar_entorno():
    """Borra carpetas previas para empezar desde cero."""
    for folder in [BASE_DIR, TEMP_DIR]:
        if os.path.exists(folder):
            print(f"🗑️ Borrando contenido previo en {folder}...")
            shutil.rmtree(folder)
    os.makedirs(BASE_DIR)

def procesar_video(video_path_in_kaggle, etiqueta):
    """Descarga, extrae frames y borra el video original."""
    target_folder = os.path.join(BASE_DIR, etiqueta)
    os.makedirs(target_folder, exist_ok=True)
    
    if not os.path.exists(TEMP_DIR):
        os.makedirs(TEMP_DIR)

    file_name = video_path_in_kaggle.split('/')[-1]
    
    try:
        print(f"\n📥 Descargando desde Kaggle: {file_name}...")
        api.dataset_download_file(DATASET_KAGGLE, video_path_in_kaggle, path=TEMP_DIR)
        
        # Kaggle siempre baja un .zip, hay que extraerlo
        zip_path = os.path.join(TEMP_DIR, file_name + ".zip")
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(TEMP_DIR)
        
        # Ruta del video ya extraído
        video_local_path = os.path.join(TEMP_DIR, file_name)
        
        cap = cv2.VideoCapture(video_local_path)
        if not cap.isOpened():
            print(f"❌ No se pudo abrir el video {file_name}")
            return

        count = 0
        saved = 0
        while saved < 10: # Sacamos 10 fotos representativas por cada video
            success, frame = cap.read()
            if not success: break
            
            # Guardamos 1 de cada 6 frames para tener variedad en los 2 segundos
            if count % 6 == 0:
                # Corrección de rotación (Giro a la izquierda)
                h, w = frame.shape[:2]
                if w > h:
                    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                
                # Nombre único: usuario + número de frame
                img_name = f"{file_name.replace('.mp4','')}_f{count:03d}.jpg"
                cv2.imwrite(os.path.join(target_folder, img_name), frame)
                saved += 1
            count += 1
            
        cap.release()
        print(f"✅ {file_name} -> {saved} imágenes en /{etiqueta}")
        
    except Exception as e:
        print(f"💥 Error procesando {file_name}: {e}")
    
    finally:
        # Limpieza quirúrgica: Borramos los archivos pesados inmediatamente
        for f in os.listdir(TEMP_DIR):
            os.remove(os.path.join(TEMP_DIR, f))

# --- FLUJO PRINCIPAL ---
if __name__ == "__main__":
    limpiar_entorno()
    
    for etiqueta, lista_videos in TAREAS.items():
        print(f"\n" + "="*40)
        print(f"📂 CATEGORÍA: {etiqueta}")
        print("="*40)
        for v in lista_videos:
            procesar_video(v, etiqueta)

    print(f"\n" + "⭐"*20)
    print(f"¡PROCESO TERMINADO, MOI!")
    print(f"Tu dataset está listo en: {os.path.abspath(BASE_DIR)}")
    print("⭐"*20)