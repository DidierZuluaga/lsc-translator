import yaml
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'config.yaml')

def load_config():
    """Carga y retorna el diccionario de configuración desde config.yaml."""
    try:
        with open(CONFIG_PATH, 'r') as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        print(f"❌ Error fatal: El archivo de configuración no se encontró en la ruta esperada: {CONFIG_PATH}")
        return None
    except yaml.YAMLError as exc:
        print(f"❌ Error fatal: Fallo al parsear el archivo YAML. Revisa la sintaxis. Error: {exc}")
        return None

def check_file_exists(file_path, file_description):
    """Verifica si un archivo requerido existe e imprime un mensaje de error si no."""
    if not os.path.exists(file_path):
        print(f"❌ Error: El archivo de {file_description} no existe en la ruta: {file_path}")
        return False
    return True