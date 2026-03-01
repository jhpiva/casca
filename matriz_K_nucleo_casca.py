import numpy as np


def _to_float_if_scalar(val):
    """Converte para float apenas se 'val' for escalar (número ou array 0d/size=1).
    Retorna None se for vetor/matriz (ex.: E por barra), para não quebrar o núcleo.
    """
    if val is None:
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    try:
        arr = np.asarray(val)
    except Exception:
        return None
    if arr.shape == ():          # 0d
        return float(arr)
    if arr.size == 1:
        return float(arr.reshape(()))
    return None


# ============================================================
# Núcleo 3D como "casca simplificada": Membrana Q4 + Placa Mindlin Q4
#   - 6 GDL por nó (GLOBAL): [ux, uy, uz, rx, ry, rz]
#   - Cada face é axis-aligned (XY ou YZ) e é montada por:
#       * Membrana (2 dof/no): deslocamentos no plano
#       * Placa Mindlin (3 dof/no): deslocamento fora do plano + 2 rotações
#   - A placa usa integração reduzida no cisalhamento (SRI 1x1) para evitar locking,
#     e permite calibração via alpha_bend (escala na flexão) e alpha_shear (cisalhamento).
#   - A membrana pode ser escalada por alpha_mem (calibração do núcleo completo).
#
# Observação importante (igual ao que você concluiu):
#   - PLACA ONLY (sem membrana) deve ficar "mole" (deslocamento grande) no seu modelo simples.
#   - A MEMBRANA entra para travar (aumentar rigidez) quando o núcleo é fechado.
#   - O AxisVM, com 1 elemento, está efetivamente mais "mole" na flexão da placa do que
#     o Mindlin Q4 FULL/FULL clássico (que trava demais por shear locking).
#
# Este arquivo implementa a versão que você já calibrava:
#   alpha_bend  ~= 0.293054   (placa 1 elemento: alvo ~114 mm)
#   alpha_mem   ~= 0.345786   (núcleo 4 faces: alvo ~0.188 mm no nó carregado)
# ============================================================

# ------------------------------
# Gauss
# ------------------------------
def gauss_2x2():
    g = 1.0/np.sqrt(3.0)
    pts = [(-g,-g),( g,-g),( g, g),(-g, g)]
    wts = [1.0, 1.0, 1.0, 1.0]
    return pts, wts

# ------------------------------
# Shape Q4 (bilinear)
# ------------------------------
def shape_Q4(xi, eta):
    N = np.array([
        0.25*(1 - xi)*(1 - eta),
        0.25*(1 + xi)*(1 - eta),
        0.25*(1 + xi)*(1 + eta),
        0.25*(1 - xi)*(1 + eta)
    ], dtype=float)

    dN_dxi = np.array([
        -0.25*(1 - eta),
         0.25*(1 - eta),
         0.25*(1 + eta),
        -0.25*(1 + eta)
    ], dtype=float)

    dN_deta = np.array([
        -0.25*(1 - xi),
        -0.25*(1 + xi),
         0.25*(1 + xi),
         0.25*(1 - xi)
    ], dtype=float)

    return N, dN_dxi, dN_deta

# ------------------------------
# Forçar CCW no plano 2D
# ------------------------------
def enforce_ccw_2d(XY4):
    """
    XY4: (4,2) coordenadas do quadrilátero no plano local 2D, ordem atual.
    Retorna perm (4,) tal que XY4[perm] fique CCW (detJ>0 na integração).
    """
    x = XY4[:, 0]
    y = XY4[:, 1]
    area2 = (x[0]*y[1]-y[0]*x[1]) + (x[1]*y[2]-y[1]*x[2]) + (x[2]*y[3]-y[2]*x[3]) + (x[3]*y[0]-y[3]*x[0])
    if area2 < 0.0:  # CW -> inverter para CCW
        return np.array([0, 3, 2, 1], dtype=int)
    return np.array([0, 1, 2, 3], dtype=int)

# ============================================================
# MEMBRANA Q4 (plane stress) - Ke 8x8 em [u, v] por nó
# ============================================================
def membrane_element_local(XY, t, E, nu):
    """
    XY: (4,2) coords 2D (no plano da face), na ordem CCW.
    Retorna Ke (8x8) para dofs [u,v] por nó.
    """
    Dm = (E/(1.0 - nu**2)) * np.array([
        [1.0, nu,  0.0],
        [nu,  1.0, 0.0],
        [0.0, 0.0, (1.0-nu)/2.0]
    ], dtype=float) * t

    Ke = np.zeros((8, 8), dtype=float)
    pts, wts = gauss_2x2()

    for (xi, eta), w in zip(pts, wts):
        _, dNdxi, dNdeta = shape_Q4(xi, eta)

        dNdxi_mat = np.column_stack((dNdxi, dNdeta))  # 4x2
        J = XY.T @ dNdxi_mat                          # 2x2
        detJ = float(np.linalg.det(J))
        if detJ <= 0.0:
            raise RuntimeError("detJ<=0 na membrana (ordem dos nós não-CCW no plano local).")

        dNdx = dNdxi_mat @ np.linalg.inv(J)           # 4x2  (col0=d/dx, col1=d/dy)

        B = np.zeros((3, 8), dtype=float)
        for a in range(4):
            B[0, 2*a  ] = dNdx[a, 0]
            B[1, 2*a+1] = dNdx[a, 1]
            B[2, 2*a  ] = dNdx[a, 1]
            B[2, 2*a+1] = dNdx[a, 0]

        Ke += (B.T @ Dm @ B) * detJ * w

    return Ke

# ============================================================
# PLACA Mindlin Q4 - Ke 12x12 em [w, thx, thy] por nó
#   - Flexão: 2x2
#   - Cisalhamento: SRI 1x1 (ponto central) -> reduz locking
#   - Escalas: alpha_bend, alpha_shear
# ============================================================
def plate_element_local_SRI(XY, t, E, nu, alpha_bend=1.0, alpha_shear=1.0, kappa=5.0/6.0):
    """
    XY: (4,2) coords 2D (no plano da face), na ordem CCW.
    Retorna Ke (12x12) para dofs [w, thx, thy] por nó.
    """
    # flexão (D * I)
    I  = t**3 / 12.0
    Df = (E/(1.0 - nu**2)) * np.array([
        [1.0, nu,  0.0],
        [nu,  1.0, 0.0],
        [0.0, 0.0, (1.0-nu)/2.0]
    ], dtype=float) * I

    # cisalhamento
    G = E/(2.0*(1.0 + nu))

    # ---- FLEXÃO (2x2) ----
    Kb = np.zeros((12, 12), dtype=float)
    pts, wts = gauss_2x2()

    for (xi, eta), w in zip(pts, wts):
        _, dNdxi, dNdeta = shape_Q4(xi, eta)
        dNdxi_mat = np.column_stack((dNdxi, dNdeta))
        J = XY.T @ dNdxi_mat
        detJ = float(np.linalg.det(J))
        if detJ <= 0.0:
            raise RuntimeError("detJ<=0 na placa (ordem dos nós não-CCW no plano local).")
        dNdx = dNdxi_mat @ np.linalg.inv(J)  # 4x2

        Bf = np.zeros((3, 12), dtype=float)
        for a in range(4):
            # [w, thx, thy] -> índices locais 0,1,2
            Bf[0, 3*a + 1] += -dNdx[a, 0]  # kxx = -d(thx)/dx
            Bf[1, 3*a + 2] += -dNdx[a, 1]  # kyy = -d(thy)/dy
            Bf[2, 3*a + 1] += -dNdx[a, 1]  # kxy = -(dthx/dy + dthy/dx)
            Bf[2, 3*a + 2] += -dNdx[a, 0]

        Kb += (Bf.T @ Df @ Bf) * detJ * w

    # ---- CISALHAMENTO (SRI 1x1 no centro) ----
    Ks = np.zeros((12, 12), dtype=float)

    xi = 0.0
    eta = 0.0
    N, dNdxi, dNdeta = shape_Q4(xi, eta)
    dNdxi_mat = np.column_stack((dNdxi, dNdeta))
    J = XY.T @ dNdxi_mat
    detJ = float(np.linalg.det(J))
    if detJ <= 0.0:
        raise RuntimeError("detJ<=0 no cisalhamento (ordem dos nós não-CCW no plano local).")
    dNdx = dNdxi_mat @ np.linalg.inv(J)

    Bs = np.zeros((2, 12), dtype=float)
    for a in range(4):
        # gamma_xz = dw/dx - thx
        Bs[0, 3*a + 0] += dNdx[a, 0]
        Bs[0, 3*a + 1] += -N[a]
        # gamma_yz = dw/dy - thy
        Bs[1, 3*a + 0] += dNdx[a, 1]
        Bs[1, 3*a + 2] += -N[a]

    # 1x1 regra -> peso = 4
    wgt = 4.0
    Ds = (kappa * G * t) * np.eye(2, dtype=float)
    Ks += (Bs.T @ Ds @ Bs) * detJ * wgt

    # combinação com escalas
    return (alpha_bend * Kb) + (alpha_shear * Ks)

# ============================================================
# MONTAGEM GLOBAL DO NÚCLEO
# ============================================================
def calcular_K_nucleo_casca(
    dados=None,
    nos=None,
    cascas=None,
    E=30e9,
    nu=0.20,
    t=0.20,
    alpha_bend=1.0,
    alpha_shear=1.0,
    alpha_mem=1.0,
    k_drill=1e-8,
    ndpn=6,
    return_parts=False
):
    """
    Monta a rigidez do núcleo (shell simplificado) no GLOBAL (ngdl x ngdl).

    Entrada preferencial:
      - dados: dicionário do seu modelo (de definir_modelo_estrut),
              contendo dados["nos"] e dados["cascas"].

    Alternativamente:
      - nos: array (N,3)
      - cascas: lista de tuplas (n1,n2,n3,n4) com índices no array 'nos'.

    Saída:
      - K_nucleo (ngdl x ngdl) = K_placa + alpha_mem * K_mem
      - se return_parts=True: retorna (K_nucleo, K_placa, K_mem)
    """
    if dados is not None:
        nos = np.asarray(dados["nos"], dtype=float)
        cascas = list(dados["cascas"])
        # se o material do seu modelo estiver em dados, usa (apenas se for escalar)
        E_try = _to_float_if_scalar(dados.get("E_concreto", None))
        if E_try is None:
            E_try = _to_float_if_scalar(dados.get("E", None))
        if E_try is not None:
            E = E_try

        nu_try = _to_float_if_scalar(dados.get("nu_concreto", None))
        if nu_try is None:
            nu_try = _to_float_if_scalar(dados.get("nu", None))
        if nu_try is not None:
            nu = nu_try

        t_try = _to_float_if_scalar(dados.get("t_nucleo", None))
        if t_try is not None:
            t = t_try

    if nos is None or cascas is None:
        raise ValueError("Passe 'dados' (recomendado) ou forneça 'nos' e 'cascas'.")

    ngdl = nos.shape[0] * ndpn
    Kp = np.zeros((ngdl, ngdl), dtype=float)  # placa (flexão+cisalhamento)
    Km = np.zeros((ngdl, ngdl), dtype=float)  # membrana

    for q in cascas:
        q = list(map(int, q))
        coords4 = nos[q, :]

        # detecta plano axis-aligned
        z_const = np.allclose(coords4[:, 2], coords4[0, 2])
        x_const = np.allclose(coords4[:, 0], coords4[0, 0])
        if not (z_const or x_const):
            raise RuntimeError("Face não axis-aligned. Este núcleo assume faces alinhadas aos eixos.")

        # projeção 2D
        if z_const:  # plano XY (normal ~ Z)
            XY2 = coords4[:, [0, 1]]  # (x,y)
        else:        # plano YZ (normal ~ X)
            XY2 = coords4[:, [1, 2]]  # (y,z)

        # garante CCW (detJ>0)
        perm = enforce_ccw_2d(XY2)
        q_ccw = [q[i] for i in perm]
        XY_ccw = XY2[perm, :]

        # --------- MEMBRANA ---------
        Ke_mem = membrane_element_local(XY_ccw, t, E, nu)

        if z_const:
            # plano XY -> u=ux, v=uy
            dofs_mem = []
            for n in q_ccw:
                dofs_mem += [6*n + 0, 6*n + 1]
        else:
            # plano YZ -> u=uy, v=uz
            dofs_mem = []
            for n in q_ccw:
                dofs_mem += [6*n + 1, 6*n + 2]

        dofs_mem = np.array(dofs_mem, dtype=int)
        Km[np.ix_(dofs_mem, dofs_mem)] += Ke_mem

        # --------- PLACA (Mindlin SRI) ---------
        Ke_pl = plate_element_local_SRI(
            XY_ccw, t, E, nu,
            alpha_bend=alpha_bend,
            alpha_shear=alpha_shear
        )

        if z_const:
            # face XY: fora do plano = uz ; rotações = rx, ry
            dofs_pl = []
            for n in q_ccw:
                dofs_pl += [6*n + 2, 6*n + 3, 6*n + 4]
        else:
            # face YZ: fora do plano = ux ; rotações = ry, rz
            dofs_pl = []
            for n in q_ccw:
                dofs_pl += [6*n + 0, 6*n + 4, 6*n + 5]

        dofs_pl = np.array(dofs_pl, dtype=int)
        Kp[np.ix_(dofs_pl, dofs_pl)] += Ke_pl

        # --------- drilling (penaliza rz de cada nó da face) ---------
        # (pequeno, só para evitar singularidade quando rotações ficam "soltas")
        if k_drill is not None and k_drill > 0.0:
            for n in q_ccw:
                Kp[6*n + 5, 6*n + 5] += (k_drill * E * t)

    K_nucleo = Kp + (alpha_mem * Km)

    if return_parts:
        return K_nucleo, Kp, Km
    return K_nucleo