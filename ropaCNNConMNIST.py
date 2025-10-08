# ============================================
# 🧠 Clasificador CNN FashionMNIST con TensorFlow (Versión en Español)
# ============================================

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import keras
from keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================
# === Clase para cargar el dataset desde CSV ===
# ============================================
class ConjuntoFashionMNIST:
    def __init__(self, ruta_csv):
        self.data = pd.read_csv(ruta_csv)
        self.etiquetas = self.data['label'].values
        self.imagenes = self.data.drop('label', axis=1).values.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    def obtener_datos(self):
        return self.imagenes, self.etiquetas


# ============================================
# === Clase del Modelo CNN ===
# ============================================
class ModeloCNN:
    def __init__(self, tamaño=(32, 32, 1)):
        self.modelo = models.Sequential([
            layers.Resizing(32, 32, interpolation='bilinear', name="redimensionar"),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(10, activation='softmax')
        ])
        self.modelo.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def entrenar(self, datos_entrenamiento, datos_validación, epocas=20, tamaño_lote=64, paciencia=3):
        """Entrena el modelo con early stopping y guarda el mejor modelo"""
        parada_temprana = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=paciencia,
            restore_best_weights=True
        )
        historial = self.modelo.fit(
            datos_entrenamiento[0], datos_entrenamiento[1],
            validation_data=datos_validación,
            epochs=epocas,
            batch_size=tamaño_lote,
            callbacks=[parada_temprana],
            verbose=1
        )
        return historial

    def guardar_modelo(self, ruta="modelo_mejor.keras"):
        """Guarda el modelo en formato .keras"""
        self.modelo.save(ruta)
        print(f"💾 Modelo guardado correctamente en: {ruta}")

    def cargar_modelo(self, ruta):
        """Carga un modelo previamente guardado"""
        self.modelo = keras.models.load_model(ruta)
        print(f"📂 Modelo cargado desde: {ruta}")

    def evaluar(self, datos_prueba):
        """Evalúa el modelo con datos de prueba"""
        pérdida, exactitud = self.modelo.evaluate(datos_prueba[0], datos_prueba[1], verbose=0)
        print(f"✅ Exactitud en prueba: {exactitud:.4f}")
        return pérdida, exactitud

    def predecir(self, imagenes):
        """Devuelve las predicciones de clase"""
        predicciones = np.argmax(self.modelo.predict(imagenes, verbose=0), axis=1)
        return predicciones


# ============================================
# === Función para mostrar métricas ===
# ============================================
def mostrar_metricas(historial):
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(historial.history['loss'], label="Pérdida de Entrenamiento")
    plt.plot(historial.history['val_loss'], label="Pérdida de Validación")
    plt.legend()
    plt.title("Evolución de la Pérdida")
    plt.subplot(1, 2, 2)
    plt.plot(historial.history['accuracy'], label="Exactitud de Entrenamiento")
    plt.plot(historial.history['val_accuracy'], label="Exactitud de Validación")
    plt.legend()
    plt.title("Evolución de la Exactitud")
    plt.show()


# ============================================
# === Función para evaluación detallada ===
# ============================================
def evaluar_modelo_completo(modelo, datos_prueba):
    imagenes, etiquetas = datos_prueba
    predicciones = modelo.predecir(imagenes)

    cm = confusion_matrix(etiquetas, predicciones)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Matriz de Confusión")
    plt.xlabel("Predicción")
    plt.ylabel("Etiqueta Real")
    plt.show()

    print("\n=== Reporte de Clasificación ===")
    print(classification_report(etiquetas, predicciones))


# ============================================
# === Función Principal ===
# ============================================
def main():
    # --- Rutas ---
    ruta_entrenamiento = r"E:\Python\ModeMNIST\data\fashion-mnist_train.csv"
    ruta_prueba = r"E:\Python\ModeMNIST\data\fashion-mnist_test.csv"

    # --- Cargar datos ---
    datos_entrenamiento = ConjuntoFashionMNIST(ruta_entrenamiento)
    datos_prueba = ConjuntoFashionMNIST(ruta_prueba)

    imagenes_train, etiquetas_train = datos_entrenamiento.obtener_datos()
    imagenes_test, etiquetas_test = datos_prueba.obtener_datos()

    # --- División entrenamiento / validación ---
    X_entrenamiento, X_validación, y_entrenamiento, y_validación = train_test_split(
        imagenes_train, etiquetas_train, test_size=0.1666, random_state=42
    )

    # --- Aumento de datos ---
    aumento_datos = keras.preprocessing.image.ImageDataGenerator(
        rotation_range=10,
        horizontal_flip=True,
        zoom_range=0.1
    )

    generador_entrenamiento = aumento_datos.flow(X_entrenamiento, y_entrenamiento, batch_size=64)

    # --- Crear y entrenar el modelo ---
    modelo = ModeloCNN()
    historial = modelo.entrenar(
        datos_entrenamiento=(generador_entrenamiento, y_entrenamiento),
        datos_validación=(X_validación, y_validación),
        epocas=20,
        tamaño_lote=64,
        paciencia=3
    )

    # --- Guardar el modelo ---
    modelo.guardar_modelo("modelo_fashionmnist.keras")

    # --- Mostrar métricas ---
    mostrar_metricas(historial)

    # --- Evaluar con datos de prueba ---
    modelo.evaluar((imagenes_test, etiquetas_test))
    evaluar_modelo_completo(modelo, (imagenes_test, etiquetas_test))


# ============================================
# === Ejecutar Script ===
# ============================================
if __name__ == "__main__":
    main()
