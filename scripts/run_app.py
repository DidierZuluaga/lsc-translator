import os
import subprocess
import sys

# Ruta relativa al script principal de Streamlit
APP_PATH = os.path.join(os.path.dirname(__file__), '..', 'interface', 'app.py')

def run_streamlit_app():
    """Ejecuta la aplicación de Streamlit."""
    
    if not os.path.exists(APP_PATH):
        print(f"❌ Error: El archivo de interfaz principal no se encontró en la ruta: {APP_PATH}")
        return

    print("🚀 Iniciando el Sistema LSC-Translator en Streamlit...")
    print("   -> Si no se abre automáticamente, accede a: http://localhost:8501")
    
    try:
        # Usamos subprocess.run para que el script de Python ejecute el módulo Streamlit
        command = [sys.executable, "-m", "streamlit", "run", APP_PATH, "--server.port", "8501"]
        subprocess.run(command, check=True)
        
    except FileNotFoundError:
        print("\n❌ Error: El comando 'streamlit' no se encontró. ¿Está instalado Streamlit?")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error al ejecutar Streamlit: {e}")
    except KeyboardInterrupt:
        print("\n\n👋 Aplicación detenida por el usuario (Ctrl+C).")

if __name__ == '__main__':
    run_streamlit_app()