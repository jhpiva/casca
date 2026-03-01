# # main.py  (mínimo e direto)

# import numpy as np

# from definir_modelo_estrut import definir_modelo_estrut, montar_propriedades_barras
# from definir_gdls import definir_gdls
# from matriz_Kglobal_3d import montar_K_global3d
# from montar_forcas_globais import montar_forcas_globais
# from resolver_sistema import resolver_sistema
# from esforcos_3d import esforcos_internos_3d
# from plotar_estrutura_original import plotar_estrutura_original
# from matriz_K_nucleo_casca import calcular_K_nucleo_casca


# # ---------------------------------------------------------
# # 1) MODELO (geometria, barras, restrições, seções, etc.)
# # ---------------------------------------------------------
# dados = definir_modelo_estrut()



# # ---------------------------------------------------------
# # 2) PROPRIEDADES DAS BARRAS (E, A, Iy, Iz ou I)
# # ---------------------------------------------------------
# dados = montar_propriedades_barras(dados)

# # ---------------------------------------------------------
# # 3) GRAUS DE LIBERDADE
# # ---------------------------------------------------------
# gdl_totais, ndpn = definir_gdls(dados["nos"], dados["modelo"])

# # 2) K DO PÓRTICO  (72 x 72)
# # -------------------------------------------------
# K_portico = montar_K_global3d(
#     dados,
#     dados["E"],
#     dados["A"],
#     dados["Iy"],
#     dados["Iz"]
# )

# # -------------------------------------------------
# # 3) K DO NÚCLEO (CASCA)  (72 x 72)
# # -------------------------------------------------
# K_nucleo = calcular_K_nucleo_casca()

# # -------------------------------------------------
# # 4) SOMA DAS RIGIDEZES  (LINHA CRÍTICA)
# # -------------------------------------------------
# K_total = K_portico + K_nucleo

# # ---------------------------------------------------------
# # 5) VETOR GLOBAL DE FORÇAS
# # ---------------------------------------------------------
# F = montar_forcas_globais(dados, ndpn)


# plotar_estrutura_original(dados, F=F, ndpn=ndpn, mostrar_labels=True)
# # ---------------------------------------------------------
# # 6) RESOLVER SISTEMA (deslocamentos globais)
# # ---------------------------------------------------------
# U, gdl_livres, gdl_fixos = resolver_sistema(K_total, F, dados, ndpn)

# # ---------------------------------------------------------
# # 7) ESFORÇOS INTERNOS (3D)
# # ---------------------------------------------------------
# res = esforcos_internos_3d(dados, U)



# # =========================================================
# # PRINTS
# # =========================================================

# print("\n==================== RESULTADOS ====================\n")

# # --- deslocamentos por GDL
# print("Deslocamentos globais U (por GDL):")
# for i, val in enumerate(U):
#     print(f"  GDL {i:3d} : {val: .6e}")
# print("")

# # --- opcional: deslocamentos por nó (mais legível)
# print("Deslocamentos por nó:")
# num_nos = dados["nos"].shape[0]

# if ndpn == 3:
#     nomes = ["ux", "uy", "rz"]
# else:
#     nomes = ["ux", "uy", "uz", "rx", "ry", "rz"]

# for no in range(num_nos):
#     base = no * ndpn
#     vals = U[base:base+ndpn]
#     linha = f"  Nó {no:2d} : "
#     for k in range(ndpn):
#         linha += f"{nomes[k]}={vals[k]: .6e}  "
#     print(linha)
# print("")

# print("max|F| =", np.max(np.abs(F)))


# # --- esforços internos por barra
# print("Esforços internos por barra (sistema LOCAL):")
# for r in res:
#     e = r["barra"]
#     print(f"\nBarra {e}  (L = {r['L']:.4f})")
#     print(f"  nó i: N={r['N_i']:+.6e}  Vy={r['Vy_i']:+.6e}  Vz={r['Vz_i']:+.6e}  Tx={r['Tx_i']:+.6e}  My={r['My_i']:+.6e}  Mz={r['Mz_i']:+.6e}")
#     print(f"  nó f: N={r['N_f']:+.6e}  Vy={r['Vy_f']:+.6e}  Vz={r['Vz_f']:+.6e}  Tx={r['Tx_f']:+.6e}  My={r['My_f']:+.6e}  Mz={r['Mz_f']:+.6e}")

# print("\n====================================================\n")

# main.py  (mínimo e direto)

import numpy as np

from definir_modelo_estrut import definir_modelo_estrut, montar_propriedades_barras
from definir_gdls import definir_gdls
from matriz_Kglobal_3d import montar_K_global3d
from montar_forcas_globais import montar_forcas_globais
from resolver_sistema import resolver_sistema
from esforcos_3d import esforcos_internos_3d
from plotar_estrutura_original import plotar_estrutura_original
from matriz_K_nucleo_casca import calcular_K_nucleo_casca


# ---------------------------------------------------------
# 1) MODELO (geometria, barras, restrições, seções, etc.)
# ---------------------------------------------------------
dados = definir_modelo_estrut()



# ---------------------------------------------------------
# 2) PROPRIEDADES DAS BARRAS (E, A, Iy, Iz ou I)
# ---------------------------------------------------------
dados = montar_propriedades_barras(dados)

# ---------------------------------------------------------
# 3) GRAUS DE LIBERDADE
# ---------------------------------------------------------
gdl_totais, ndpn = definir_gdls(dados["nos"], dados["modelo"])

# 2) K DO PÓRTICO  (72 x 72)
# -------------------------------------------------
K_portico = montar_K_global3d(
    dados,
    dados["E"],
    dados["A"],
    dados["Iy"],
    dados["Iz"]
)

# -------------------------------------------------
# 3) K DO NÚCLEO (CASCA)  (72 x 72)
# -------------------------------------------------
K_nucleo = calcular_K_nucleo_casca(
    dados,
    E=30e9,
    nu=0.20,
    t=0.20,
    alpha_bend=0.293054,
    alpha_shear=1.0,
    alpha_mem=0.345786,
    k_drill=1e-8
)

# -------------------------------------------------
# 4) SOMA DAS RIGIDEZES  (LINHA CRÍTICA)
# -------------------------------------------------
K_total = K_portico + K_nucleo

# ---------------------------------------------------------
# 5) VETOR GLOBAL DE FORÇAS
# ---------------------------------------------------------
F = montar_forcas_globais(dados, ndpn)


plotar_estrutura_original(dados, F=F, ndpn=ndpn, mostrar_labels=True)
# ---------------------------------------------------------
# 6) RESOLVER SISTEMA (deslocamentos globais)
# ---------------------------------------------------------
U, gdl_livres, gdl_fixos = resolver_sistema(K_total, F, dados, ndpn)

# ---------------------------------------------------------
# 7) ESFORÇOS INTERNOS (3D)
# ---------------------------------------------------------
res = esforcos_internos_3d(dados, U)



# =========================================================
# PRINTS
# =========================================================

print("\n==================== RESULTADOS ====================\n")

# --- deslocamentos por GDL
print("Deslocamentos globais U (por GDL):")
for i, val in enumerate(U):
    print(f"  GDL {i:3d} : {val: .6e}")
print("")

# --- opcional: deslocamentos por nó (mais legível)
print("Deslocamentos por nó:")
num_nos = dados["nos"].shape[0]

if ndpn == 3:
    nomes = ["ux", "uy", "rz"]
else:
    nomes = ["ux", "uy", "uz", "rx", "ry", "rz"]

for no in range(num_nos):
    base = no * ndpn
    vals = U[base:base+ndpn]
    linha = f"  Nó {no:2d} : "
    for k in range(ndpn):
        linha += f"{nomes[k]}={vals[k]: .6e}  "
    print(linha)
print("")

print("max|F| =", np.max(np.abs(F)))


# --- esforços internos por barra
print("Esforços internos por barra (sistema LOCAL):")
for r in res:
    e = r["barra"]
    print(f"\nBarra {e}  (L = {r['L']:.4f})")
    print(f"  nó i: N={r['N_i']:+.6e}  Vy={r['Vy_i']:+.6e}  Vz={r['Vz_i']:+.6e}  Tx={r['Tx_i']:+.6e}  My={r['My_i']:+.6e}  Mz={r['Mz_i']:+.6e}")
    print(f"  nó f: N={r['N_f']:+.6e}  Vy={r['Vy_f']:+.6e}  Vz={r['Vz_f']:+.6e}  Tx={r['Tx_f']:+.6e}  My={r['My_f']:+.6e}  Mz={r['Mz_f']:+.6e}")

print("\n====================================================\n")
