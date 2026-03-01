import numpy as np
from matriz_viga3d import matriz_viga3d

def montar_K_global3d(dados, E_list, A_list, Iy_list, Iz_list):
    """
    Monta a matriz global de rigidez K (3D).
    - Cada nó tem 6 graus de liberdade: [ux, uy, uz, rx, ry, rz]
    - Cada barra tem 12 graus de liberdade (6 do nó i + 6 do nó j)
    """

    nos    = dados["nos"]
    barras = dados["barras"]

    gdl_por_no = 6
    num_nos = nos.shape[0]
    gdl_total = gdl_por_no * num_nos

    K = np.zeros((gdl_total, gdl_total))

    # percorre cada barra
    for e in range(barras.shape[0]):

        ni = int(barras[e, 0])
        nj = int(barras[e, 1])

        xi = nos[ni]
        xj = nos[nj]

        E  = E_list[e]
        A  = A_list[e]
        Iy = Iy_list[e]
        Iz = Iz_list[e]

        # rigidez do elemento já no global (12x12)
        k_e, _, _ = matriz_viga3d(E, A, Iy, Iz, xi, xj)

        # graus de liberdade globais do nó i
        gdl_i = [
            gdl_por_no*ni + 0,
            gdl_por_no*ni + 1,
            gdl_por_no*ni + 2,
            gdl_por_no*ni + 3,
            gdl_por_no*ni + 4,
            gdl_por_no*ni + 5
        ]

        # graus de liberdade globais do nó j
        gdl_j = [
            gdl_por_no*nj + 0,
            gdl_por_no*nj + 1,
            gdl_por_no*nj + 2,
            gdl_por_no*nj + 3,
            gdl_por_no*nj + 4,
            gdl_por_no*nj + 5
        ]

        # junta os 12 GDLs do elemento
        gdl = gdl_i + gdl_j

        # monta K global somando k_e
        for i in range(12):
            for j in range(12):
                K[gdl[i], gdl[j]] += k_e[i, j]

    return K
