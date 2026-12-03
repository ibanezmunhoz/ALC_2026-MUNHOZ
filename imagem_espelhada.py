import numpy as np


def imagem_espelhada(v, a, b):
    """
    Calcula a imagem espelhada de v no plano gerado por a e b.

    Parâmetros:
        v: vetor que será espelhado.
        a, b: vetores linearmente independentes que geram o plano.

    Retorno:
        Vetor coluna de dimensão n contendo a imagem espelhada.
    """
    v = np.asarray(v, dtype=float).reshape(-1, 1)
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(-1, 1)

    if not (v.shape == a.shape == b.shape):
        raise ValueError("Os três vetores devem ter a mesma dimensão.")

    A = np.hstack((a, b))

    if np.linalg.matrix_rank(A) < 2:
        raise ValueError(
            "Os vetores a e b devem ser linearmente independentes."
        )

    # Obtém uma base ortonormal para o plano.
    Q, _ = np.linalg.qr(A, mode="reduced")

    # Calcula a projeção ortogonal de v sobre o plano.
    projecao = Q @ (Q.T @ v)

    # Mantém a componente no plano e inverte a perpendicular.
    return 2 * projecao - v


if __name__ == "__main__":
    # Exemplo: reflexão em relação ao plano xy.
    v = [[2], [3], [4]]
    a = [[1], [0], [0]]
    b = [[1], [1], [0]]

    resultado = imagem_espelhada(v, a, b)

    print("Vetor original:")
    print(np.asarray(v))

    print("\nVetor espelhado:")
    print(np.round(resultado, 10))