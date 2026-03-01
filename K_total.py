import numpy as np

def somar_Ks(K_portico, K_nucleo):
    """
    Soma direta das matrizes de rigidez do pórtico e do núcleo.

    Entradas:
        K_portico : matriz (72 x 72)
        K_nucleo  : matriz (72 x 72)

    Saída:
        K_total   : matriz (72 x 72)
    """

    # verificação mínima (bem explícita)
    if K_portico.shape != K_nucleo.shape:
        raise ValueError("As matrizes K não têm o mesmo tamanho.")

    # soma direta
    K_total = K_portico + K_nucleo

    return K_total
