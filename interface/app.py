import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import os
from collections import deque
from scripts.utils import load_config, check_file_exists

# --- Configuración y Carga de Recursos ---

st.set_page_config(page_title="LSC Translator ", layout="wide")

# Cargar configuraciones
config = load_config()
if not config: st.error("Fallo crítico al cargar la configuración."); st.stop()

CLASSES = config['system']['class_names']
MODEL_PATH = config['paths']['model_save_path']

# Verificar modelo (debe ser la primera verificación crítica)
if not check_file_exists(MODEL_PATH, "Modelo LSC"):
    st.error("❌ Modelo no encontrado. Ejecuta 'python scripts/train_model.py' primero.")
    st.stop()
    
# Cargar el modelo de Deep Learning (Uso de st.cache_resource para optimizar la carga)
@st.cache_resource
def load_lsc_model():
    """Carga el modelo Keras DNN entrenado."""
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        st.success(f"Modelo cargado correctamente. Versión: {os.path.basename(MODEL_PATH)}")
        return model
    except Exception as e:
        st.error(f"Fallo al cargar el modelo: {e}")
        return None

model = load_lsc_model()
if model is None: st.stop()

# Inicializar MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Búfer para el suavizado temporal de predicciones (Smoothing Buffer)
BUFFER_SIZE = 15 # 15 frames para estabilizar el resultado
prediction_buffer = deque(maxlen=BUFFER_SIZE)

# --- Funciones de Inferencia ---

def extract_landmarks_features(results):
    """Extrae el vector de 63 dimensiones (x, y, z) de la mano detectada."""
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0].landmark
        landmarks = []
        for landmark in hand_landmarks:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
        
        return np.array(landmarks).flatten().reshape(1, -1)
    return None

def predict_and_smooth(features):
    """Realiza la predicción, aplica suavizado y retorna la letra LSC."""
    prediction = model.predict(features, verbose=0)
    predicted_class_idx = np.argmax(prediction)
    
    # Agregar la predicción al búfer para la toma de decisiones
    prediction_buffer.append(predicted_class_idx)
    
    # Aplicar la moda (most frequent) sobre el búfer
    final_pred_idx = max(set(prediction_buffer), key=prediction_buffer.count)
    
    return CLASSES[final_pred_idx]

# --- Interfaz y Bucle de Video ---

st.title("🎓 Sistema de Reconocimiento de Lenguaje de Señas Colombiano (LSC)")
st.caption("Implementado con MediaPipe y DNN")

# Diseño de la Interfaz
col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Cámara en Tiempo Real (Visión por Computador)")
    frame_placeholder = st.empty()

with col2:
    st.subheader("Traducción LSC")
    prediction_display = st.empty()
    st.markdown("---")
    st.subheader("Información Técnica")
    st.info(f"""
    - **Clases Reconocidas:** {config['system']['num_classes']} ({CLASSES[0]} - {CLASSES[-1]})
    - **Features de Entrada:** {config['system']['input_dim']} (Landmarks 3D)
    - **Estabilización:** {BUFFER_SIZE} frames (Para reducir el 'flickering').
    """)


# Inicializar la Captura de Video
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

with mp_hands.Hands(
    model_complexity=config['mediapipe']['model_complexity'], 
    min_detection_confidence=config['mediapipe']['min_detection_confidence'], 
    min_tracking_confidence=config['mediapipe']['min_tracking_confidence']
) as hands:

    # Bucle principal de procesamiento de frames
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("⚠️ No se pudo acceder a la cámara. Revisa las conexiones.")
            break

        frame = cv2.flip(frame, 1) # Espejo
        display_frame = frame.copy()
        
        # Procesamiento MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = hands.process(rgb_frame)
        
        current_prediction = "Esperando la Seña..."
        
        features = extract_landmarks_features(results)

        if features is not None:
            # 1. Realizar la predicción
            current_prediction = predict_and_smooth(features)
            
            # 2. Dibujar la mano y los landmarks
            rgb_frame.flags.writeable = True
            mp_drawing.draw_landmarks(
                display_frame, 
                results.multi_hand_landmarks[0], 
                mp_hands.HAND_CONNECTIONS
            )
            
            # 3. Mostrar el resultado en el frame
            cv2.putText(
                display_frame, 
                f"LSC: {current_prediction}", 
                (50, 450), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                3, 
                (0, 255, 0), # Verde Fuerte
                6, 
                cv2.LINE_AA
            )
        
        # Actualizar la interfaz (BGR a RGB para Streamlit)
        frame_placeholder.image(cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB), use_column_width=True)

        # Actualizar el panel de predicción
        with prediction_display.container():
            st.metric(label="Letra Reconocida (Suavizada)", value=current_prediction)
            
    # Limpieza final
    cap.release()
    cv2.destroyAllWindows()