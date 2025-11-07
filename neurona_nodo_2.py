import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

def train_neurona_2_nodos(epochs: int = 500, lr: float = 0.1, verbose: bool = False):
	# Entradas (2 features)
	cantidad_cigarros_dia = np.array([0, 5, 10, 15, 20, 25, 30, 40], dtype=float)
	anios_fumando = np.array([0, 2, 5, 8, 12, 15, 20, 25], dtype=float)
	entradas = np.array(list(zip(cantidad_cigarros_dia, anios_fumando)))

	# Salida
	nivel_riesgo_salud = np.array([0, 20, 35, 50, 65, 75, 85, 95], dtype=float)

	# Modelo
	capa_salida = tf.keras.layers.Dense(units=1, input_shape=[2])
	modelo = tf.keras.Sequential([capa_salida])
	modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss='mean_squared_error')

	# Entrenamiento
	hist = modelo.fit(entradas, nivel_riesgo_salud, epochs=epochs, verbose=0 if not verbose else 1)

	return modelo, capa_salida, hist

if __name__ == "__main__":
	modelo, capa, hist = train_neurona_2_nodos()
	pesos, sesgo = capa.get_weights()  # pesos shape: (2,1)
	print("=== PARÁMETROS (2 nodos) ===")
	print(f"Peso 'Cigarros' (w1): {pesos[0][0]:.4f}")
	print(f"Peso 'Años'    (w2): {pesos[1][0]:.4f}")
	print(f"Sesgo (b): {sesgo[0]:.4f}")

	valores_prueba = np.array([
		[0, 0],
		[10, 5],
		[20, 10],
		[35, 20]
	], dtype=float)
	preds = modelo.predict(valores_prueba, verbose=0)
	for i, (cig, anos) in enumerate(valores_prueba):
		print(f"Cigarros: {int(cig):2}, Años: {int(anos):2} -> Riesgo: {preds[i][0]:.2f}")