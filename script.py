import cv2
import mediapipe as mp
import numpy as np
import face_recognition
from skimage.feature import graycomatrix, graycoprops

# Inicializar MediaPipe para detección de rostros
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)

def extraer_metrica_textura(patch):
    """Calcula la homogeneidad y contraste de un parche de imagen."""
    # Convertir a gris si es necesario
    if len(patch.shape) == 3:
        patch = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    
    # Crear la matriz de co-ocurrencia (GLCM)
    glcm = graycomatrix(patch, distances=[1], angles=[0, 45, 90, 135], levels=256, symmetric=True, normed=True)
    
    # Extraer propiedades (promediando en todos los ángulos)
    homogeneidad = np.mean(graycoprops(glcm, 'homogeneity'))
    contraste = np.mean(graycoprops(glcm, 'contrast'))
    return homogeneidad, contraste

def procesar_video(ruta_video):
    cap = cv2.VideoCapture(ruta_video)
    reporte_datos = []  # Lista para almacenar datos del reporte
    
    # Variables para tracking de rostros con face_recognition
    rostros_conocidos = []  # Lista de encodings de rostros conocidos
    ids_rostros = []        # IDs correspondientes a cada rostro conocido
    proximo_id = 1          # ID para asignar al siguiente rostro nuevo
    
    # Colores fijos para cada ID de rostro
    colores_rostros = {
        1: (0, 255, 0),      # Verde
        2: (255, 0, 0),      # Azul  
        3: (0, 255, 255),    # Amarillo
        4: (255, 0, 255),    # Magenta
        5: (255, 255, 0),    # Cyan
        6: (0, 165, 255),    # Naranja
        7: (128, 0, 128),    # Púrpura
        8: (255, 192, 203),  # Rosa
        9: (255, 255, 255),  # Blanco
        10: (128, 128, 128)  # Gris
    }
    
    # Obtener información del video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    current_frame = 0
    
    def identificar_rostro(frame, x, y, w, h):
        """Identifica el rostro usando face_recognition y retorna su ID"""
        nonlocal proximo_id
        
        # Extraer la región del rostro
        rostro_region = frame[y:y+h, x:x+w]
        rostro_rgb = cv2.cvtColor(rostro_region, cv2.COLOR_BGR2RGB)
        
        # Obtener encoding del rostro
        encodings = face_recognition.face_encodings(rostro_rgb)
        if not encodings:
            return None  # No se pudo obtener encoding
        
        rostro_encoding = encodings[0]
        
        # Comparar con rostros conocidos
        if rostros_conocidos:
            coincidencias = face_recognition.compare_faces(rostros_conocidos, rostro_encoding, tolerance=0.6)
            if True in coincidencias:
                # Encontró coincidencia, retornar ID existente
                indice = coincidencias.index(True)
                return ids_rostros[indice]
        
        # Nuevo rostro, agregar a la base de datos
        rostros_conocidos.append(rostro_encoding)
        nuevo_id = proximo_id
        ids_rostros.append(nuevo_id)
        proximo_id += 1
        print(f"🆕 Nuevo rostro detectado: Rostro{nuevo_id}")
        return nuevo_id
    
    print("Controles:")
    print("A: Frame anterior")
    print("S: Frame siguiente") 
    print("Espacio: Frame siguiente")
    print("Q: Salir")
    
    while True:
        # Ir al frame actual
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        ret, frame = cap.read()
        if not ret: 
            current_frame = max(0, current_frame - 1)
            continue
        
        frame_num = current_frame + 1  # Número de frame para mostrar (1-indexado)
        # Detectar rostro
        results = face_detection.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                ih, iw, _ = frame.shape
                x, y, w, h = int(bbox.xmin * iw), int(bbox.ymin * ih), \
                             int(bbox.width * iw), int(bbox.height * ih)
                
                # Identificar rostro usando face_recognition
                rostro_id = identificar_rostro(frame, x, y, w, h)
                
                # Si no se pudo identificar, usar un ID temporal para este frame
                if rostro_id is None:
                    rostro_id = 999  # ID temporal para rostros no identificables
                    print("⚠️  Rostro detectado pero no identificable")

                # Extraer parche de la mejilla (aproximado)
                # Tomamos una pequeña región interna para evitar bordes o vello
                x_p, y_p, w_p, h_p = x + w//4, y + h//2, w//4, h//4
                patch = frame[y_p:y_p+h_p, x_p:x_p+w_p]

                if patch.size > 0:
                    h_val, c_val = extraer_metrica_textura(patch)
                    
                    # Lógica de decisión mejorada (ajustar según tus pruebas)
                    # Las máscaras suelen tener h_val > 0.75 y c_val muy bajo
                    label = "MASCARA" if (h_val > 0.75 and c_val < 0.1) else "HUMANO"
                    
                    # Usar color fijo para este ID de rostro
                    color = colores_rostros.get(rostro_id, (255, 255, 255))  # Blanco por defecto
                    
                    # Almacenar datos para el reporte (solo si es identificable)
                    if rostro_id != 999:
                        reporte_datos.append({
                            'frame': frame_num,
                            'rostro': f'Rostro{rostro_id}',
                            'homogeneidad': h_val,
                            'contraste': c_val,
                            'clasificacion': label
                        })

                    # SIEMPRE dibujar resultados (incluso para rostros no identificables)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    etiqueta_rostro = f"Rostro{rostro_id}" if rostro_id != 999 else "Rostro?"
                    cv2.putText(frame, f"{etiqueta_rostro}: {label} (H:{h_val:.2f} C:{c_val:.2f})", (x, y-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 2)

        # Mostrar información del frame
        cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow('Analizador Nivel 2 - Test de Textura', frame)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('q'): 
            break
        elif key == ord('a') or key == ord('A'):  # A para atrás
            current_frame = max(0, current_frame - 1)
            print(f"A ← Frame anterior: {current_frame + 1}")
        elif key == ord('s') or key == ord('S'):  # S para adelante
            current_frame = min(total_frames - 1, current_frame + 1)
            print(f"S → Frame siguiente: {current_frame + 1}")
        elif key == 32:  # Espacio
            current_frame = min(total_frames - 1, current_frame + 1)
            print(f"Espacio → Frame siguiente: {current_frame + 1}")
        # Si presiona otra tecla, avanza frame (comportamiento anterior)
        else:
            current_frame = min(total_frames - 1, current_frame + 1)

    cap.release()
    cv2.destroyAllWindows()
    
    # Generar reporte final
    with open('reporte_analisis.txt', 'w', encoding='utf-8') as f:
        f.write("=== REPORTE DE ANÁLISIS DE TEXTURA ===\n\n")
        f.write(f"Video analizado: {ruta_video}\n")
        f.write(f"Total de frames con rostros detectados: {len(reporte_datos)}\n\n")
        f.write("Frame\tRostro\t\tHomogeneidad\tContraste\tClasificación\n")
        f.write("-" * 65 + "\n")
        
        for dato in reporte_datos:
            f.write(f"{dato['frame']}\t{dato['rostro']}\t\t{dato['homogeneidad']:.3f}\t\t{dato['contraste']:.3f}\t\t{dato['clasificacion']}\n")
        
        # Estadísticas
        if reporte_datos:
            homogeneidades = [d['homogeneidad'] for d in reporte_datos]
            contrastes = [d['contraste'] for d in reporte_datos]
            mascaras = len([d for d in reporte_datos if d['clasificacion'] == 'MASCARA'])
            humanos = len([d for d in reporte_datos if d['clasificacion'] == 'HUMANO'])
            
            f.write("\n=== ESTADÍSTICAS ===\n")
            f.write(f"Frames clasificados como MÁSCARA: {mascaras}\n")
            f.write(f"Frames clasificados como HUMANO: {humanos}\n")
            f.write(f"Homogeneidad promedio: {np.mean(homogeneidades):.3f}\n")
            f.write(f"Homogeneidad mín/máx: {np.min(homogeneidades):.3f} / {np.max(homogeneidades):.3f}\n")
            f.write(f"Contraste promedio: {np.mean(contrastes):.3f}\n")
            f.write(f"Contraste mín/máx: {np.min(contrastes):.3f} / {np.max(contrastes):.3f}\n")
    
    print(f"\n✅ Reporte generado: reporte_analisis.txt")
    print(f"📊 Frames analizados: {len(reporte_datos)}")

# Prueba con el video que descargues o captures
procesar_video('masktest.mp4')