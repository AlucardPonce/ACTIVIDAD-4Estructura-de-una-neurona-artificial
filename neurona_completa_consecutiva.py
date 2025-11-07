from neurona import train_neurona_1_nodo
from neurona_nodo_2 import train_neurona_2_nodos
import numpy as np

def main():
	print("Entrenando neurona de 1 nodo (1 feature)...")
	m1, c1, _ = train_neurona_1_nodo(epochs=500, lr=0.1)
	p1, b1 = c1.get_weights()
	print(f"[1 nodo] peso={p1[0][0]:.4f}, sesgo={b1[0]:.4f}")

	print("\nEntrenando neurona de 2 nodos (2 features)...")
	m2, c2, _ = train_neurona_2_nodos(epochs=500, lr=0.1)
	p2, b2 = c2.get_weights()
	print(f"[2 nodos] w1={p2[0][0]:.4f}, w2={p2[1][0]:.4f}, b={b2[0]:.4f}")

	# Predicción combinada de ejemplo
	x = np.array([[15, 8]], dtype=float)
	y = m2.predict(x, verbose=0)[0][0]
	print(f"\nEjemplo -> Cigarros=15, Años=8 => Riesgo: {y:.2f}")

if __name__ == "__main__":
	main()
