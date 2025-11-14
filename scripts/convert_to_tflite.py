#!/usr/bin/env python
"""
Script pour convertir le modèle Keras en TensorFlow Lite.
Utile si le modèle est trop lourd pour Azure Web App (F1).
"""
import sys
from pathlib import Path
import logging
import tensorflow as tf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def convert_keras_to_tflite(model_path: str, output_path: str):
    """
    Convertit un modèle Keras en TensorFlow Lite.
    
    Args:
        model_path: Chemin vers le modèle Keras (.h5 ou saved_model)
        output_path: Chemin de sortie pour le fichier .tflite
    """
    logger.info(f"Chargement du modèle Keras depuis {model_path}")
    
    # Charger le modèle
    model = tf.keras.models.load_model(model_path)
    
    logger.info("Conversion en TensorFlow Lite...")
    
    # Convertir
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optimisations pour réduire la taille
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Conversion
    tflite_model = converter.convert()
    
    # Sauvegarder
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'wb') as f:
        f.write(tflite_model)
    
    logger.info(f"Modèle TFLite sauvegardé: {output_path}")
    logger.info(f"Taille: {output_file.stat().st_size / (1024 * 1024):.2f} MB")


def load_and_predict_tflite(tflite_path: str, input_data):
    """
    Charge un modèle TFLite et fait une prédiction.
    
    Args:
        tflite_path: Chemin vers le fichier .tflite
        input_data: Données d'entrée (numpy array)
    
    Returns:
        Prédiction
    """
    # Charger l'interpréteur
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    
    # Obtenir les tensors d'entrée et de sortie
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Charger les données
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    # Lancer l'inférence
    interpreter.invoke()
    
    # Obtenir le résultat
    output_data = interpreter.get_tensor(output_details[0]['index'])
    
    return output_data


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Convertir un modèle Keras en TensorFlow Lite")
    parser.add_argument("--model", required=True, help="Chemin vers le modèle Keras")
    parser.add_argument("--output", required=True, help="Chemin de sortie pour le fichier .tflite")
    
    args = parser.parse_args()
    
    convert_keras_to_tflite(args.model, args.output)

