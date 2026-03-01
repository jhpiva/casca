import numpy as np

def resolver_sistema(K, f, dados, ndpn):
    """
    Resolve K * U = f, impondo restrições.
    ndpn = 3 (2D) ou 6 (3D)
    restricoes = { no: [0/1, 0/1, ...] }  (1 = fixo)
    """

    # garante vetores 1D
    K = K.copy()
    f = np.asarray(f, dtype=float).reshape(-1)

    # 1) total de GDL
    n_gdl = len(f)

    # 2) montar lista de GDL fixos (restritos)
    gdl_fixos = []
    restricoes = dados["restricoes"]

    for no in restricoes:
        restritos = restricoes[no]   # exemplo: [1,1,1] (2D) ou [1,1,1,1,1,1] (3D)
        base = no * ndpn             # primeiro GDL do nó

        for k in range(ndpn):
            if restritos[k] == 1:
                gdl_fixos.append(base + k)

    gdl_fixos = np.array(gdl_fixos, dtype=int)

    # 3) GDL livres = todos menos os fixos
    todos = np.arange(n_gdl, dtype=int)
    gdl_livres = np.setdiff1d(todos, gdl_fixos)

    # 4) sistema reduzido
    K_LL = K[np.ix_(gdl_livres, gdl_livres)]
    f_L  = f[gdl_livres]

    # 5) resolve deslocamentos livres
    U_L = np.linalg.solve(K_LL, f_L)

    # 6) vetor completo de deslocamentos (fixos = 0)
    U = np.zeros(n_gdl, dtype=float)
    U[gdl_livres] = U_L

    return U, gdl_livres, gdl_fixos
