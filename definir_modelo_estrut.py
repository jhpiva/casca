import numpy as np

def definir_modelo_estrut(x_sec=None):
    modelo = "3D"  # troque para "3D" quando quiser

    
    # nos = np.array([
    #     [0.0, 0.0, 0.0],   # 0
    #     [0.0, 3,   0.0],   # 1
    #     [2,  0.0, 0.0],   # 2
    #     [2,  3,   0.0],   # 3
    #     [0.0, 0.0, 2 ],   # 4
    #     [0.0, 3,   2 ],   # 5
    #     [2,  0.0, 2 ],    # 6
    #     [2,  3,   2 ],    # 7
    #     [0.0, 0.0, 4] ,  #8
    #     [0.0, 3.0, 4],   #9
    #     [2.0, 0.0, 4],  #10
    #     [2.0, 3.0, 4],   # 11
    # ], dtype=float)
    nos = np.array([
        [0.0, 0.0, 0.0],   # 0
        [0.0, 3,   0.0],   # 1
        [2,  0.0, 0.0],   # 2
        [2,  3,   0.0],   # 3
        [0.0, 0.0, 2 ],   # 4
        [0.0, 3,   2 ],   # 5
        [2,  0.0, 2 ],    # 6
        [2,  3,   2 ],    # 7
        [0.0, 0.0, 4] ,  #8
        [0.0, 3.0, 4],   #9
        [2.0, 0.0, 4],  #10
        [2.0, 3.0, 4],  #11
        [0.0, 6.0, 0] ,  #12
        [2.0, 6.0, 0],   #13
        [0.0, 6.0, 2],  #14
        [2.0, 6.0, 2],  #15
        [0.0, 6.0, 4] ,  #16
        [2.0, 6.0, 4],   #17
        [0.0, 9.0, 0],  #18
        [2.0, 9.0, 0],  #19
        [0.0, 9.0, 2] ,  #20
        [2.0, 9.0, 2],   #21
        [0.0, 9.0, 4],  #22
        [2.0, 9.0, 4],  #23
        
    ], dtype=float)
    
    cascas = [
        (4, 6, 7, 5),      # face z=3  (normal +Z)
        (8, 10, 11, 9),    # face z=5  (normal +Z)
        (4, 5, 9, 8),      # parede x=0 (normal +X)
        (6, 10, 11, 7),    # z=5
        (5, 7, 15, 14),
        (9, 11, 17, 16),
        (5, 14, 16, 9),
        (7, 11, 17, 15),
        (14, 15, 21, 20),
        (16, 17, 23, 22),
        (14, 20, 22, 16),
        (15, 17, 23, 21),
        ]

    barras = np.array([
       [0, 1],  # Pilar A
       [2, 3],  # Pilar B
       #[4, 5],  # Pilar C
       #[6, 7],  # Pilar D
       [1, 3],  # Viga topo AB (em x)
       [3, 7],  # Viga topo BD (em z)
       #[7, 5],  # Viga topo DC (em x)
       [5, 1],  # Viga topo CA (em z)
       [1, 12],
       [3, 13],
       [12, 13],
       [13, 15],
       [14, 12],
       [12, 18],
       [13, 19],
       [18, 19],
       [19, 21],
       [20, 18],
       
       
    ], dtype=int)

    restricoes = {
        0: [1,1,1,1,1,1],
        2: [1,1,1,1,1,1],
        4: [1,1,1,1,1,1],
        6: [1,1,1,1,1,1],
        8: [1,1,1,1,1,1],
        10: [1,1,1,1,1,1],
    }

    barras_carregadas = []

    tipos = ['pilar', 'pilar','viga','viga','viga','pilar', 'pilar','viga','viga','viga','pilar', 'pilar','viga','viga','viga'
     ]
    
    
    n_barras = barras.shape[0]

    secoes_pilar = [
        {"shape": "RECT_SOLID", "b": 0.2, "h": 0.40, "E": 30e9},
    ]
    secoes_viga = [
        {"shape": "RECT_SOLID", "b": 0.2, "h": 0.40, "E": 30e9},
    ]

    # vetor de escolha por barra (um índice por elemento)
    if x_sec is None:
        x_sec = np.zeros(n_barras, dtype=int)
    else:
        x_sec = np.asarray(x_sec, dtype=int)
        if x_sec.size != n_barras:
            raise ValueError(f"x_sec deve ter tamanho {n_barras} (número de barras).")

    dados = {
        "modelo": modelo,
        "nos": nos,
        "barras": barras,
        "tipos": tipos,
        "x_sec": x_sec,
        "secoes_pilar": secoes_pilar,
        "secoes_viga": secoes_viga,
        "restricoes": restricoes,
        "barras_carregadas": barras_carregadas,
        "cascas": cascas,
    }

    return dados  # <<< FALTAVA ISTO


def propriedades_secao(sec, modelo="3D"):
    shape = sec["shape"].upper()

    if shape == "RECT_SOLID":
        b = float(sec["b"]); h = float(sec["h"])
        A  = b * h
        Iz = (b * h**3) / 12.0
        Iy = (h * b**3) / 12.0

    elif shape == "RHS":
        b = float(sec["b"]); h = float(sec["h"]); t = float(sec["t"])
        bi = b - 2.0*t
        hi = h - 2.0*t
        A  = b*h - bi*hi
        Iz = (b*h**3 - bi*hi**3) / 12.0
        Iy = (h*b**3 - hi*bi**3) / 12.0

    else:
        raise ValueError(f"Shape '{sec['shape']}' não suportado.")

    modelo = modelo.upper()
    if modelo == "2D":
        return {"A": A, "I": Iz}
    elif modelo == "3D":
        return {"A": A, "Iy": Iy, "Iz": Iz}
    else:
        raise ValueError("modelo deve ser '2D' ou '3D'.")


def montar_propriedades_barras(dados):
    modelo = dados["modelo"]
    tipos = dados["tipos"]
    x_sec = dados["x_sec"]

    secoes_pilar = dados["secoes_pilar"]
    secoes_viga  = dados["secoes_viga"]

    n_barras = len(tipos)

    E_list = np.zeros(n_barras)
    A_list = np.zeros(n_barras)

    # se for 2D: I_list
    # se for 3D: Iy_list e Iz_list
    if modelo.upper() == "2D":
        I_list = np.zeros(n_barras)
    else:
        Iy_list = np.zeros(n_barras)
        Iz_list = np.zeros(n_barras)

    for e, tipo in enumerate(tipos):
        idx_raw = x_sec[e]

        if tipo == "pilar":
            idx = int(np.clip(idx_raw, 0, len(secoes_pilar) - 1))
            sec = secoes_pilar[idx]
        elif tipo == "viga":
            idx = int(np.clip(idx_raw, 0, len(secoes_viga) - 1))
            sec = secoes_viga[idx]
        else:
            raise ValueError(f"Tipo de barra desconhecido: {tipo}")

        # módulo de elasticidade
        E_list[e] = sec["E"]

        # propriedades geométricas
        props = propriedades_secao(sec, modelo)
        A_list[e] = props["A"]

        if modelo.upper() == "2D":
            I_list[e] = props["I"]
        else:
            Iy_list[e] = props["Iy"]
            Iz_list[e] = props["Iz"]

    # armazena no próprio dicionário
    dados["E"] = E_list
    dados["A"] = A_list

    if modelo.upper() == "2D":
        dados["I"] = I_list
    else:
        dados["Iy"] = Iy_list
        dados["Iz"] = Iz_list

    return dados
