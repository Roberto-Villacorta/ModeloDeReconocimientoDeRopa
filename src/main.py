from modelo_cnn import ModeloFashionCNN
import tensorflow as tf
from sklearn.model_selection import train_test_split
import numpy as np

def main():
    # Entrenamiento en 200 épocas
    epocas = 200

    # 1️⃣ Cargar Fashion-MNIST usando tf.keras.datasets
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    # Redimensionar y convertir a float32
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32')
    x_test  = x_test.reshape(-1, 28, 28, 1).astype('float32')

    # 2️⃣ Dividir entrenamiento / validación
    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=10000, random_state=42
    )

    # 3️⃣ Crear modelo
    modelo = ModeloFashionCNN()

    # 4️⃣ Entrenar (200 épocas por defecto)
    historial = modelo.entrenar(x_train, y_train, x_val, y_val, epochs=epocas, batch_size=64)

    # 5️⃣ Evaluar en datos de prueba
    modelo.evaluar(x_test, y_test)

    # 6️⃣ Guardar modelo entrenado
    modelo.guardar(f"models/modelo_fashion{epocas}.keras")

if __name__ == "__main__":
    main()
