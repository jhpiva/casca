import numpy as np

def matriz_viga3d(E, A, Iy, Iz, xi, xj, tol_col=1e-12):
    """
    Rigidez 3D (12x12) para elemento de pórtico (Euler-Bernoulli), sem torção (Mx).
    DOFs por nó: [ux, uy, uz, rx, ry, rz]

    Convenção de orientação da seção (regra do seu projeto):
      - PILARES:  b || X_global  e  h || Z_global
                 -> y_local ~ X_global, z_local ~ Z_global
      - VIGAS: seção "em pé", h || Y_global
                 -> y_local ~ Y_global

    Entradas:
      xi, xj = coordenadas dos nós (3,)
      E, A, Iy, Iz = propriedades do elemento

    Saídas:
      k_global (12x12), T (12x12), L
    """

    xi = np.asarray(xi, dtype=float).reshape(3,)
    xj = np.asarray(xj, dtype=float).reshape(3,)

    # -------------------------------------------------
    # 1) Geometria: direção e comprimento
    # -------------------------------------------------
    d = xj - xi
    L = float(np.linalg.norm(d))
    if L <= 0.0:
        raise ValueError("Elemento com comprimento zero.")

    ex = d / L  # eixo x_local

    # eixos globais de referência
    Xg = np.array([1.0, 0.0, 0.0], dtype=float)
    Yg = np.array([0.0, 1.0, 0.0], dtype=float)
    Zg = np.array([0.0, 0.0, 1.0], dtype=float)

    # -------------------------------------------------
    # 2) Escolha do v_ref conforme regra do projeto
    #    - "Pilar": elemento quase vertical (alinhado com Yg ou Zg)
    #      -> base b alinhada com Xg => y_local ~ Xg
    #    - "Viga": caso geral (não vertical)
    #      -> seção em pé => y_local ~ Yg
    # -------------------------------------------------
    alinh_Y = abs(np.dot(ex, Yg))
    alinh_Z = abs(np.dot(ex, Zg))

    if (alinh_Y > 0.90) or (alinh_Z > 0.90):
        # Pilar: força orientação da seção
        v_ref = Xg
    else:
        # Viga: "em pé"
        v_ref = Yg

    # projeta v_ref no plano perpendicular a ex -> vira y_local candidato
    ytmp = v_ref - np.dot(v_ref, ex) * ex
    n_y = np.linalg.norm(ytmp)

    # fallback se v_ref colinear com ex
    if n_y < tol_col:
        # tenta outro eixo global
        v_ref2 = Zg if np.linalg.norm(Zg - np.dot(Zg, ex) * ex) > tol_col else Xg
        ytmp = v_ref2 - np.dot(v_ref2, ex) * ex
        n_y = np.linalg.norm(ytmp)
        if n_y < tol_col:
            raise ValueError("Não foi possível definir ey (v_ref colinear com ex).")

    ey = ytmp / n_y
    ez = np.cross(ex, ey)
    n_z = np.linalg.norm(ez)
    if n_z < tol_col:
        raise ValueError("Não foi possível definir ez (cross(ex,ey) ~ 0).")
    ez = ez / n_z

    # -------------------------------------------------
    # 2.1) Fixar 'flip' de sinal para consistência global
    #      (evita que ey/ez mudem de sinal entre elementos)
    #      Para PILARES queremos z_local apontando aproximadamente para +Z_global
    #      Para VIGAS queremos y_local apontando aproximadamente para +Y_global
    # -------------------------------------------------
    if (alinh_Y > 0.90) or (alinh_Z > 0.90):
        # Pilar: z_local ~ +Z_global
        if np.dot(ez, Zg) < 0.0:
            ey *= -1.0
            ez *= -1.0
    else:
        # Viga: y_local ~ +Y_global
        if np.dot(ey, Yg) < 0.0:
            ey *= -1.0
            ez *= -1.0

    # -------------------------------------------------
    # 3) Matriz de transformação T (12x12)
    #    Observação: R tem linhas = eixos locais expressos no global
    # -------------------------------------------------
    R = np.vstack([ex, ey, ez])  # 3x3
    T = np.zeros((12, 12), dtype=float)
    T[0:3,  0:3]  = R
    T[3:6,  3:6]  = R
    T[6:9,  6:9]  = R
    T[9:12, 9:12] = R

    # -------------------------------------------------
    # 4) Rigidez local 3D (12x12) - sem torção
    #    DOFs por nó: [ux, uy, uz, rx, ry, rz]
    # -------------------------------------------------
    a  = E * A  / L

    # flexão no plano x-y (deslocamento em y, rotação em z) -> usa Iz
    b1 = 12.0 * E * Iz / L**3
    b2 =  6.0 * E * Iz / L**2
    b3 =  4.0 * E * Iz / L
    b4 =  2.0 * E * Iz / L

    # flexão no plano x-z (deslocamento em z, rotação em y) -> usa Iy
    c1 = 12.0 * E * Iy / L**3
    c2 =  6.0 * E * Iy / L**2
    c3 =  4.0 * E * Iy / L
    c4 =  2.0 * E * Iy / L

    k_local = np.array([
        [ a,  0,  0,  0,  0,  0, -a,  0,  0,  0,  0,  0],
        [ 0, b1,  0,  0,  0, b2,  0, -b1, 0,  0,  0, b2],
        [ 0,  0, c1,  0, -c2, 0,  0,  0, -c1, 0, -c2, 0],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],  # rx (torção) desativado
        [ 0,  0, -c2, 0,  c3, 0,  0,  0,  c2, 0,  c4, 0],
        [ 0, b2,  0,  0,  0, b3,  0, -b2, 0,  0,  0, b4],

        [-a,  0,  0,  0,  0,  0,  a,  0,  0,  0,  0,  0],
        [ 0, -b1, 0,  0,  0, -b2, 0,  b1, 0,  0,  0, -b2],
        [ 0,  0, -c1, 0,  c2, 0,  0,  0,  c1, 0,  c2, 0],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],  # rx
        [ 0,  0, -c2, 0,  c4, 0,  0,  0,  c2, 0,  c3, 0],
        [ 0, b2,  0,  0,  0, b4, 0, -b2, 0,  0,  0, b3]
    ], dtype=float)

    # -------------------------------------------------
    # 5) Transformar para o sistema global
    # -------------------------------------------------
    k_global = T.T @ k_local @ T

    return k_global, T, L
