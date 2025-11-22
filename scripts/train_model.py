import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from scripts.utils import load_config, check_file_exists

# --- Inicialización del Sistema ---
config = load_config()
if not config: exit()

MODEL_SAVE_PATH = config['paths']['model_save_path']
LANDMARKS_PATH = config['paths']['landmarks_file']
LABELS_PATH = config['paths']['labels_file']
NUM_CLASSES = config['system']['num_classes']
INPUT_DIM = config['system']['input_dim']

def load_data():
    """Carga los datos preprocesados de los archivos .npy."""
    if not (check_file_exists(LANDMARKS_PATH, 'features (X)') and 
            check_file_exists(LABELS_PATH, 'etiquetas (y)')):
        return None, None
    
    X = np.load(LANDMARKS_PATH)
    y = np.load(LABELS_PATH)
    
    if X.shape[1] != INPUT_DIM:
        print(f"❌ Error de dimensión: X tiene {X.shape[1]} features, se esperaban {INPUT_DIM}.")
        return None, None
        
    return X, y

def create_dnn_model(input_shape, num_classes):
    """Define y compila la arquitectura de la Red Neuronal Densa (DNN)."""
    
    print("\n🏗️ Construyendo modelo DNN...")
    model = Sequential([
        # Capa de entrada: 63 features (landmarks)
        Dense(256, activation='relu', input_shape=(input_shape,)),
        Dropout(0.3),
        
        # Capa oculta intermedia
        Dense(128, activation='relu'),
        Dropout(0.3),
        
        # Capa de salida: 27 neuronas con activación Softmax para clasificación
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=config['model']['optimizer'],
        loss=config['model']['loss_function'],
        metrics=['accuracy']
    )
    return model

def train_model():
    """Proceso completo de carga, split, entrenamiento y guardado del modelo."""
    print("📚 [LSC-Translator] Iniciando el Entrenamiento de la Clasificador DNN...")
    
    X, y = load_data()
    if X is None:
        return

    # 1. Separación de datos (Entrenamiento y Validación 80/20)
    test_ratio = config['model']['test_split_ratio']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=42, stratify=y
    )
    print(f"☑️ Dataset cargado y dividido: Train ({len(X_train)}), Validación ({len(X_test)})")
    
    # 2. Creación del modelo
    model = create_dnn_model(INPUT_DIM, NUM_CLASSES)
    model.summary()

    # 3. Callbacks: Monitoreo y optimización del entrenamiento
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    # Guardar el modelo con la mejor precisión de validación
    checkpoint = ModelCheckpoint(
        filepath=MODEL_SAVE_PATH, 
        monitor='val_accuracy', 
        mode='max',
        save_best_only=True, 
        verbose=1
    )
    # Detención temprana si la pérdida no mejora después de 10 épocas
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        restore_best_weights=True
    )
    
    # 4. Entrenamiento
    print("\n⏳ Iniciando bucle de entrenamiento...")
    history = model.fit(
        X_train, y_train,
        epochs=config['model']['epochs'],
        batch_size=config['model']['batch_size'],
        validation_data=(X_test, y_test),
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    print(f"\n✅ Entrenamiento completado. Mejor modelo guardado en: {MODEL_SAVE_PATH}")
    
    # Opcional: Evaluar el mejor modelo cargado
    best_model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    loss, acc = best_model.evaluate(X_test, y_test, verbose=0)
    print(f"📊 Precisión final del modelo en datos de validación: {acc*100:.2f}%")

if __name__ == '__main__':
    train_model()