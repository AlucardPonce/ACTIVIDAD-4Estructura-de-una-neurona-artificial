import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

def train_neurona_1_nodo(epochs: int = 500, lr: float = 0.1, verbose: bool = False):
	# Datos
	cantidad_cigarros_dia = np.array([0, 5, 10, 15, 20, 25, 30, 40], dtype=float)
	nivel_riesgo_salud = np.array([0, 20, 35, 50, 65, 75, 85, 95], dtype=float)

	# Modelo
	capa_salida = tf.keras.layers.Dense(units=1, input_shape=[1])
	modelo_lineal = tf.keras.Sequential([capa_salida])
	modelo_lineal.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss='mean_squared_error')

	# Entrenamiento
	hist = modelo_lineal.fit(cantidad_cigarros_dia, nivel_riesgo_salud, epochs=epochs, verbose=0 if not verbose else 1)

	return modelo_lineal, capa_salida, hist

if __name__ == "__main__":
	modelo, capa, hist = train_neurona_1_nodo()
	pesos, sesgo = capa.get_weights()
	print("=== PARÁMETROS (1 nodo) ===")
	print(f"Peso: {pesos[0][0]:.4f}")
	print(f"Sesgo: {sesgo[0]:.4f}")

	# Predicciones rápidas de ejemplo
	for v in [0, 10, 20, 35, 50]:
		p = modelo.predict(np.array([v]), verbose=0)[0][0]
		print(f"Cigarros/día: {v:2} -> Riesgo: {p:.2f}")
