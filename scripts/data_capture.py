import os
import cv2
import time
import mediapipe as mp
import numpy as np
from scripts.utils import load_config

# --- Inicialización del Sistema ---
config = load_config()
if not config: exit()

CLASSES = config['system']['class_names']
RAW_DIR = config['paths']['data_raw_dir']
NUM_SAMPLES = config['capture']['samples_per_class']
FPS = config['capture']['capture_fps']

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

class DatasetCapture:
    """Gestiona la captura interactiva de imágenes para el dataset LSC."""
    
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        # Configuración de resolución de cámara (HD 720p)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)
        
        self.hands_model = mp_hands.Hands(
            model_complexity=config['mediapipe']['model_complexity'],
            min_detection_confidence=config['mediapipe']['min_detection_confidence']
        )
        print(f"☑️ Inicialización de cámara y MediaPipe OK (FPS: {FPS})")

    def __del__(self):
        """Libera la cámara al destruir el objeto."""
        if self.cap.isOpened():
            self.cap.release()
            cv2.destroyAllWindows()

    def capture_class(self, class_name, num_samples):
        """Bucle principal para la captura de muestras de una clase específica."""
        class_path = os.path.join(RAW_DIR, class_name)
        os.makedirs(class_path, exist_ok=True)
        
        # Conteo inicial de imágenes existentes
        initial_count = len(os.listdir(class_path))
        
        print(f"\n=================================================")
        print(f"|  CAPTURA LSC: CLASE {class_name} | {num_samples} MUESTRAS REQUERIDAS |")
        print(f"=================================================")
        print("  -> Tienes 5 segundos para prepararte.")
        time.sleep(5) 
        
        current_sample = initial_count
        start_time = time.time()
        
        while current_sample < num_samples:
            ret, frame = self.cap.read()
            if not ret: break

            frame = cv2.flip(frame, 1) # Efecto espejo
            display_frame = frame.copy()
            
            # --- Detección de Mano ---
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands_model.process(rgb_frame)

            hand_detected = False
            if results.multi_hand_landmarks:
                hand_detected = True
                
                # Dibujar los landmarks y conexiones
                mp_drawing.draw_landmarks(
                    display_frame, 
                    results.multi_hand_landmarks[0], 
                    mp_hands.HAND_CONNECTIONS
                )
            
            # --- Gestión del HUD (Heads-Up Display) ---
            color = (0, 255, 0) if hand_detected else (0, 0, 255)
            text_status = "LISTO (Mano Detectada)" if hand_detected else "POSICIONA LA MANO"
            
            # Mostrar Progreso
            cv2.putText(display_frame, f"CLASE: {class_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(display_frame, f"MUESTRA: {current_sample + 1}/{num_samples}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display_frame, text_status, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
            
            # --- Guardar la Muestra ---
            if hand_detected:
                # La captura se realiza a una frecuencia controlada (1/FPS segundos)
                if time.time() - start_time >= (1 / FPS):
                    # Guardamos el frame ORIGINAL, sin los dibujos de MediaPipe
                    file_name = f"{class_name}_{int(time.time() * 1000)}.jpg"
                    cv2.imwrite(os.path.join(class_path, file_name), frame)
                    current_sample += 1
                    start_time = time.time()
            
            cv2.imshow('Captura de Dataset LSC', display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q') or current_sample >= num_samples: 
                break
        
        print(f"✅ Clase {class_name} finalizada. Total de muestras guardadas: {len(os.listdir(class_path))}.")
        cv2.destroyAllWindows()


def main():
    """Punto de entrada para el script de captura con menú interactivo."""
    
    print("\n==========================================================================")
    print(" | 📷 LSC-Translator: Herramienta de Captura de Dataset | ")
    print("==========================================================================")
    
    try:
        capturer = DatasetCapture()
    except Exception as e:
        print(f"❌ Error al inicializar la captura: {e}. ¿Está la cámara en uso?")
        return

    while True:
        print("\n📋 OPCIONES:")
        print("   1. Capturar una clase específica")
        print(f"   2. Capturar todas las clases (Alfabeto completo: {NUM_SAMPLES} muestras c/u)")
        print("   3. Salir")
        
        choice = input("\n 👉  Selecciona una opción (1-3): ").strip()
        
        if choice == "1":
            print("\n 📝 CLASES DISPONIBLES:")
            for i, cls in enumerate(CLASSES, 1):
                print(f"   {i:2d}. {cls}")
            
            try:
                class_idx = int(input("\n 👉  Número de clase: ")) - 1
                if 0 <= class_idx < len(CLASSES):
                    class_name = CLASSES[class_idx]
                    num_samples = int(input(f" 👉  Número de muestras (default {NUM_SAMPLES}): ") or NUM_SAMPLES)
                    capturer.capture_class(class_name, num_samples)
                else:
                    print(" ❌ Índice inválido.")
            except ValueError:
                print(" ❌ Entrada inválida. Debe ser un número.")
        
        elif choice == "2":
            samples = int(input(f" 👉  Muestras por clase (default {NUM_SAMPLES}): ") or NUM_SAMPLES)
            print("=================================================")
            print("  ⚠️ INICIANDO CAPTURA MASIVA: NO INTERRUMPIR ⚠️")
            print("=================================================")
            for class_name in CLASSES:
                capturer.capture_class(class_name, samples)
            print("\n🎉 ¡Captura de dataset finalizada!")
            break
        
        elif choice == "3":
            print("\n 👋 ¡Hasta pronto!")
            break
        
        else:
            print(" ❌ Opción inválida.")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Programa detenido por el usuario.")