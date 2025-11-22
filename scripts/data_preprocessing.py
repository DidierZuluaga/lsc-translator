import os
import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm
from tensorflow.keras.utils import to_categorical
from scripts.utils import load_config, check_file_exists

# --- Inicialización del Sistema ---
config = load_config()
if not config: exit()

CLASSES = config['system']['class_names']
RAW_DIR = config['paths']['data_raw_dir']
LANDMARKS_FILE = config['paths']['landmarks_file']
LABELS_FILE = config['paths']['labels_file']
INPUT_DIM = config['system']['input_dim']

mp_hands = mp.solutions.hands

def extract_landmarks(frame, hands_model):
    """Procesa un frame para extraer y normalizar los 21 landmarks 3D."""
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands_model.process(rgb_frame)

    if results.multi_hand_landmarks:
        # Solo tomamos la primera mano detectada
        hand_landmarks = results.multi_hand_landmarks[0]
        
        landmarks = []
        for landmark in hand_landmarks.landmark:
            # Vector [x1, y1, z1, x2, y2, z2, ..., x21, y21, z21]
            landmarks.extend([landmark.x, landmark.y, landmark.z])
            
        return np.array(landmarks, dtype=np.float32)
    
    return None

def preprocess_data():
    """Recorre las imágenes en el directorio raw, extrae landmarks y guarda el dataset."""
    print("\n🔬 [LSC-Translator] Iniciando el Preprocesamiento de Datos (Imágenes -> Features)...")
    
    if not os.path.isdir(RAW_DIR):
        print(f"❌ Error: Directorio de datos brutos no encontrado: '{RAW_DIR}'.")
        print("  -> Por favor, ejecuta 'data_capture.py' o asegúrate de que 'data/raw' existe.")
        return

    all_landmarks = []
    all_labels = []

    # Inicializar el modelo de MediaPipe Hands
    with mp_hands.Hands(
        model_complexity=config['mediapipe']['model_complexity'],
        min_detection_confidence=config['mediapipe']['min_detection_confidence']
    ) as hands:

        for class_index, class_name in enumerate(CLASSES):
            class_dir = os.path.join(RAW_DIR, class_name)
            
            if not os.path.isdir(class_dir) or not os.listdir(class_dir):
                print(f"⚠️ Aviso: Saltando clase '{class_name}'. Directorio vacío o no existe.")
                continue
                
            images = [f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            print(f"\n📂 Procesando clase: {class_name} ({len(images)} imágenes)")
            
            for image_name in tqdm(images, desc=f"  -> {class_name}"):
                image_path = os.path.join(class_dir, image_name)
                
                frame = cv2.imread(image_path)
                if frame is None:
                    continue
                    
                landmarks = extract_landmarks(frame, hands)
                
                # Se valida que el vector de features sea de 63 dimensiones
                if landmarks is not None and landmarks.shape[0] == INPUT_DIM:
                    all_landmarks.append(landmarks)
                    all_labels.append(class_index)

    # 1. Convertir a arrays NumPy
    X = np.array(all_landmarks, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int32)
    
    if X.shape[0] == 0:
        print("❌ Error: No se pudo extraer ningún landmark válido. Revisa tus imágenes.")
        return
    
    # 2. Codificar las etiquetas (One-Hot Encoding)
    y_encoded = to_categorical(y, num_classes=config['system']['num_classes'])

    # 3. Guardar los archivos de salida
    os.makedirs(os.path.dirname(LANDMARKS_FILE), exist_ok=True)
    
    np.save(LANDMARKS_FILE, X)
    np.save(LABELS_FILE, y_encoded)
    
    print("\n✅ Preprocesamiento completado y datos guardados.")
    print(f"   Total de muestras finales para entrenamiento: {X.shape[0]}")
    print(f"   Ruta de features (X): {LANDMARKS_FILE}")


if __name__ == '__main__':
    preprocess_data()