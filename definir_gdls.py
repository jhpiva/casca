
import numpy as np

def definir_gdls(nos, modelo):
    num_nos = nos.shape[0]

    if modelo == "2D":
        ndpn = 3
    else:
        ndpn = 6
    num_gdl = ndpn * num_nos
    gdl_totais = np.arange(num_gdl)

    return gdl_totais, ndpn


def gdls_do_no(ind_no, ndpn):
    """
    Retorna os índices globais dos GDLs associados ao nó 'ind_no'.
    Ex.: ind_no=0, ndpn=3 -> array([0,1,2])
         ind_no=1, ndpn=3 -> array([3,4,5])
         ind_no=7, ndpn=6 -> array([42,43,44,45,46,47])
    """
    inicio = ind_no * ndpn
    fim = inicio + ndpn
    return np.arange(inicio, fim)



def gdls_do_elemento(no_i, no_j, ndpn):
    """
    Retorna os índices globais dos GDLs do elemento que conecta no_i e no_j.
    2D: retorna 6 índices (3 do nó i + 3 do nó j)
    3D: retorna 12 índices (6 do nó i + 6 do nó j)
    """
    gdls_i = gdls_do_no(no_i, ndpn)
    gdls_j = gdls_do_no(no_j, ndpn)
    return np.concatenate((gdls_i, gdls_j))

def definir_fixos_livres(nos, ndpn, restricoes):
    # 1) número de nós
    num_nos = nos.shape[0]

    # 2) número total de graus de liberdade
    num_gdl = num_nos * ndpn

    # 3) lista com todos os graus de liberdade (0 até num_gdl-1)
    gdl_totais = list(range(num_gdl))

    # 4) montar a lista de graus de liberdade fixos
    gdl_fixos = []

    # percorre cada nó que aparece nas restrições
    for no in restricoes:
        fixo = restricoes[no]  # por exemplo [1,1,1] no 2D

        # grau de liberdade global do primeiro DOF desse nó
        base = no * ndpn

        
        # se trava[pos] == 1, então esse gdl é fixo
        for k in range(ndpn):
            if fixo[k] == 1:
                gdl_fixos.append(base + k)

        # OBS: quando você for para 3D, você adiciona:
        # if trava[3]==1: gdl_fixos.append(base+3) ...
        # até base+5

    # 5) agora os livres são: tudo que NÃO está em gdl_fixos
    gdl_livres = []

    for gdl in gdl_totais:
        if gdl not in gdl_fixos:
            gdl_livres.append(gdl)

    return gdl_fixos, gdl_livres



