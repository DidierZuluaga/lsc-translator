# 🎓 Sistema de Reconocimiento Automático de Lenguaje de Señas Colombiano (LSC-Translator)

## I. Introducción

El **LSC-Translator** es un proyecto de tesis que implementa un sistema de reconocimiento de gestos del alfabeto dactilológico LSC en tiempo real. La solución se basa en la combinación de técnicas de **Visión por Computador** (MediaPipe Hands) y **Deep Learning** (Redes Neuronales Densas - DNN) para lograr una traducción rápida y precisa de 27 clases de señas.

### 📚 Metodología Clave

1.  **Detección de Manos:** Se utiliza el modelo **MediaPipe Hands** para identificar la mano y extraer 21 puntos clave (landmarks).
2.  **Extracción de Features:** Los 21 landmarks son transformados en un vector de 63 dimensiones (X, Y, Z por punto), sirviendo como vector de características de entrada.
3.  **Clasificación:** Una Red Neuronal Densa (DNN) es entrenada para clasificar el vector de 63 features en una de las 27 clases de salida.
4.  **Inferencia en Tiempo Real:** La aplicación de Streamlit consume el modelo entrenado para predecir las señas desde el *feed* de la cámara web.

## II. Guía de Ejecución

Asegúrate de ejecutar estos pasos en el entorno de consola (`MINGW64` o `cmd`) dentro del directorio raíz (`lsc-translator/`).

### Paso 1: Instalación de Dependencias

```bash
pip install -r requirements.txt
