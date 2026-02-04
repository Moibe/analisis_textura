import kagglehub
import os

dataset = "trainingdatapro/ibeta-level-1-liveness-detection-dataset-part-1"

# Bajamos solo los dos videos clave
videos_interes = [
    "notebook/exps/real.mp4",
    "notebook/exps/mask3d.mp4"
]

print("🚀 Bajando muestras estratégicas...")
for v in videos_interes:
    path = kagglehub.dataset_download(dataset, path=v)
    print(f"✅ Descargado: {v} en {path}")