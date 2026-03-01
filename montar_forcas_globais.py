import numpy as np

def montar_forcas_globais(dados, ndpn):
    nos = dados["nos"]
    num_nos = nos.shape[0]
    num_gdl = num_nos * ndpn
       

    F = np.zeros(num_gdl)

    Dn_nom = -5000.0  # N/m
    Ln_nom = -5000.0  # N/m
    Wn_nom = 10.0e4  # N

    coef_D = 1.0
    coef_L = 1.0
    coef_W = 1.0

    Dd = coef_D * Dn_nom
    Ld = coef_L * Ln_nom
    Wd = coef_W * Wn_nom

    q = Dd + Ld

    # cargas nodais
    if ndpn == 3:
        cargas_nodais = {
            2: [ +Wd/2.0, 0.0, 0.0 ],
            1: [ +Wd,     0.0, 0.0 ],
        }
    elif ndpn == 6:
        cargas_nodais = {
            3: [ 0, 0.0, 10.0e4, 0.0, 0.0, 0.0 ],
            1: [ 0, 0.0,  10.0e4, 0.0, 0.0, 0.0 ],
            12: [ 0, 0.0, 10.0e4, 0.0, 0.0, 0.0 ],
            13: [ 0, 0.0,  10.0e4, 0.0, 0.0, 0.0 ],
            18: [ 0, 0.0, 10.0e4, 0.0, 0.0, 0.0 ],
            19: [ 0, 0.0,  10.0e4, 0.0, 0.0, 0.0 ],
        }
    else:
        raise ValueError("ndpn deve ser 3 (2D) ou 6 (3D).")

    for no in cargas_nodais:
        valores = cargas_nodais[no]
        base = no * ndpn
        for k in range(ndpn):
            F[base + k] += valores[k]

    # cargas distribuídas (aqui é o lugar certo!)
    barras_carregadas = dados["barras_carregadas"] # exemplo (viga)
    
    # 👉 CHECAGEM ENTRA AQUI
    n_barras = dados["barras"].shape[0]
    for e in barras_carregadas:
        if e < 0 or e >= n_barras:
            raise ValueError(
                f"Barra {e} não existe. Use índices entre 0 e {n_barras-1}."
            )


    if ndpn == 3:
        F = somar_carga_distribuida_2d(F, dados, ndpn, q, barras_carregadas)

    elif ndpn == 6:
        F = somar_carga_distribuida_3d_horizontal(F, dados, ndpn, q, barras_carregadas)

    return F

def feq_local_qy_uniforme(q, L):
    fe_local = np.array([
        0.0,
        q * L / 2.0,
        q * L**2 / 12.0,
        0.0,
        q * L / 2.0,
       -q * L**2 / 12.0,
    ], dtype=float)
    return fe_local


def feq_local_qy_uniforme_3d_horizontal(q, L):
    """
    Carga distribuída uniforme q (N/m) aplicada em Fy (vertical y),
    assumindo barra horizontal ao longo de x.

    Retorna:
    [Fx_i,Fy_i,Fz_i,Mx_i,My_i,Mz_i, Fx_j,Fy_j,Fz_j,Mx_j,My_j,Mz_j]
    """
    fe_local = np.array([
        0.0,  q*L/2.0, 0.0, 0.0, 0.0,  q*L**2/12.0,
        0.0,  q*L/2.0, 0.0, 0.0, 0.0, -q*L**2/12.0,
    ], dtype=float)
    return fe_local

def somar_carga_distribuida_2d(F, dados, ndpn, q, barras_carregadas):
    nos = dados["nos"]
    barras = dados["barras"]
   

    for e in barras_carregadas:
        no_i = int(barras[e, 0])
        no_j = int(barras[e, 1])

        xi, yi = nos[no_i, 0], nos[no_i, 1]
        xj, yj = nos[no_j, 0], nos[no_j, 1]

        L = ((xj - xi)**2 + (yj - yi)**2)**0.5

        fe_local = feq_local_qy_uniforme(q, L)

        # GDLs globais do nó i e do nó j (2D)
        base_i = no_i * ndpn
        base_j = no_j * ndpn

        # soma no vetor global nos DOFs correspondentes
        # [Fx_i, Fy_i, Mz_i] no nó i
        F[base_i + 0] += fe_local[0]
        F[base_i + 1] += fe_local[1]
        F[base_i + 2] += fe_local[2]

        # [Fx_j, Fy_j, Mz_j] no nó j
        F[base_j + 0] += fe_local[3]
        F[base_j + 1] += fe_local[4]
        F[base_j + 2] += fe_local[5]

    return F


def somar_carga_distribuida_3d_horizontal(F, dados, ndpn, q, barras_carregadas):
    nos = dados["nos"]
    barras = dados["barras"]

    for e in barras_carregadas:
        no_i = int(barras[e, 0])
        no_j = int(barras[e, 1])

        xi, yi, zi = nos[no_i, 0], nos[no_i, 1], nos[no_i, 2]
        xj, yj, zj = nos[no_j, 0], nos[no_j, 1], nos[no_j, 2]

        # regra do seu modelo: carga distribuída só em barras horizontais
        # horizontal ao longo de x => y e z iguais
        if abs(yi - yj) > 1e-12 or abs(zi - zj) > 1e-12:
            raise ValueError(f"Barra {e} não é horizontal (exige y e z iguais nos dois nós).")

        L = abs(xj - xi)
        if L <= 0:
            raise ValueError(f"Barra {e} tem comprimento zero.")

        fe_local = feq_local_qy_uniforme_3d_horizontal(q, L)

        base_i = no_i * ndpn
        base_j = no_j * ndpn

        # soma no nó i (6 componentes)
        for k in range(6):
            F[base_i + k] += fe_local[k]

        # soma no nó j (6 componentes)
        for k in range(6):
            F[base_j + k] += fe_local[6 + k]

    return F

  
