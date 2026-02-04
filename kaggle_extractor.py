import cv2
import os
import shutil

def extraer_frames_derechos_v2(video_path, nombre_etiqueta):
    output_dir = f"dataset_preparado/{nombre_etiqueta}"
    
    # Limpieza total para no mezclar fotos de cabeza con las nuevas
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)
        
    cap = cv2.VideoCapture(video_path)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % 3 == 0:
            # CAMBIO AQUÍ: Giramos a la IZQUIERDA para que no queden de cabeza
            if width > height: 
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
            file_name = f"{nombre_etiqueta}_{saved_count:03d}.jpg"
            cv2.imwrite(os.path.join(output_dir, file_name), frame)
            saved_count += 1
        frame_count += 1
        
    cap.release()
    print(f"✅ ¡Logrado! Carpeta '{nombre_etiqueta}' actualizada con {saved_count} imágenes al derecho.")

# Ejecuta para ambos videos
extraer_frames_derechos_v2(r"C:\Users\usuario\.cache\kagglehub\datasets\trainingdatapro\ibeta-level-1-liveness-detection-dataset-part-1\versions\7\notebook/exps/real.mp4", "Humano_Real")
extraer_frames_derechos_v2(r"C:\Users\usuario\.cache\kagglehub\datasets\trainingdatapro\ibeta-level-1-liveness-detection-dataset-part-1\versions\7\notebook/exps/mask3d.mp4", "Mascara_Papel_3D")