import numpy as np


def _validar_vetor_coluna(vetor, nome):
    arr = np.asarray(vetor, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 1 or arr.shape[0] < 1:
        raise ValueError(
            f"O argumento '{nome}' deve ser um vetor coluna de dimensão n >= 1."
        )
    return arr


def imagem_espelhada(v, a, b):
    """
    Calcula a imagem espelhada do vetor coluna v em relação ao plano
    que passa pela origem e é gerado pelos vetores coluna a e b.

    Parâmetros:
        v: vetor coluna (n, 1), com n >= 2, a ser espelhado.
        a, b: vetores coluna (n, 1) linearmente independentes
              que geram o plano.

    Retorno:
        np.ndarray de forma (n, 1) contendo a imagem espelhada de v.
    """
    v_col = _validar_vetor_coluna(v, "v")
    a_col = _validar_vetor_coluna(a, "a")
    b_col = _validar_vetor_coluna(b, "b")

    if not (v_col.shape == a_col.shape == b_col.shape):
        raise ValueError("Os vetores v, a e b devem ter a mesma dimensão.")

    base_plano = np.hstack((a_col, b_col))

    if np.linalg.matrix_rank(base_plano) < 2:
        raise ValueError(
            "Os vetores a e b devem ser linearmente independentes."
        )

    # Base ortonormal (n, 2) para o subespaço gerado por a e b.
    q, _ = np.linalg.qr(base_plano, mode="reduced")

    # Projeção ortogonal de v sobre o plano.
    projecao = q @ (q.T @ v_col)

    # Inverte apenas a componente ortogonal ao plano: v' = proj + (proj - v).
    return 2.0 * projecao - v_col


if __name__ == "__main__":
    # Exemplo tridimensional: plano gerado por a e b no plano xy.
    v = np.array([[2.0], [3.0], [4.0]])
    a = np.array([[1.0], [0.0], [0.0]])
    b = np.array([[1.0], [1.0], [0.0]])

    resultado = imagem_espelhada(v, a, b)

    print("Vetor original v:")
    print(v)

    print("\nImagem espelhada v':")
    print(np.round(resultado, 10))