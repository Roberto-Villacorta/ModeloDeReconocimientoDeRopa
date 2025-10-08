    # 🔹 Alternativa (si tf.keras no está disponible)
import keras
from keras import layers, models
import tensorflow as tf  # por si se usa tf en otra parte

class ModeloFashionCNN:
    """
    Clase que define, entrena, evalúa y guarda un modelo CNN
    para el dataset Fashion-MNIST utilizando TensorFlow/Keras.
    Compatible con entornos que usan keras independiente.
    """

    def __init__(self, input_shape=(28, 28, 1), num_classes=10, epocas_defecto=200):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.epocas_defecto = epocas_defecto
        self.modelo = self._crear_modelo()
        self._compilar_modelo()

    def _crear_modelo(self):
        """Crea el modelo CNN con capas de aumento de datos modernas."""
        modelo = models.Sequential([
            # Aumento de datos
            layers.Rescaling(1./255, input_shape=self.input_shape),
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),

            # Bloques convolucionales
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),

            # Clasificación
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        return modelo

    def _compilar_modelo(self):
        """Configura el modelo para el entrenamiento."""
        self.modelo.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

    def entrenar(self, x_train, y_train, x_val, y_val, epochs=None, batch_size=64):
        """Entrena el modelo con early stopping."""
        if epochs is None:
            epochs = self.epocas_defecto  # Usa 200 por defecto

        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=20, restore_best_weights=True
        )

        print(f"🚀 Entrenando modelo durante {epochs} épocas...")
        historial = self.modelo.fit(
            x_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, y_val),
            callbacks=[early_stop],
            verbose=1
        )
        return historial

    def evaluar(self, x_test, y_test):
        """Evalúa el modelo en el conjunto de prueba."""
        resultados = self.modelo.evaluate(x_test, y_test, verbose=0)
        print(f"✅ Pérdida en prueba: {resultados[0]:.4f} | Exactitud: {resultados[1]*100:.2f}%")
        return resultados

    def guardar(self, ruta_modelo="modelo_fashion.keras"):
        """Guarda el modelo entrenado en formato Keras moderno (.keras)."""
        self.modelo.save(ruta_modelo)
        print(f"💾 Modelo guardado en: {ruta_modelo}")
