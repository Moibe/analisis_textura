import cv2

# Rutas que me pasaste
video_real = r"C:\Users\usuario\.cache\kagglehub\datasets\trainingdatapro\ibeta-level-1-liveness-detection-dataset-part-1\versions\7\notebook/exps/real.mp4"
video_mask = r"C:\Users\usuario\.cache\kagglehub\datasets\trainingdatapro\ibeta-level-1-liveness-detection-dataset-part-1\versions\7\notebook/exps/mask3d.mp4"

def diagnosticar(path, nombre):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duracion = total_frames / fps if fps > 0 else 0
    print(f"--- {nombre} ---")
    print(f"📊 Cuadros totales: {total_frames}")
    print(f"🎞️ FPS: {fps}")
    print(f"⏱️ Duración: {duracion:.2f} seg\n")
    cap.release()

diagnosticar(video_real, "Video Real")
diagnosticar(video_mask, "Video Máscara 3D")