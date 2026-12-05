"""Comparações pareadas do preparo no treino interno."""
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd


EQUACAO = "1 - média_dos_pares_finitos(|r_i - r_j|) / 2"
MIN_OBSERVACOES = 3
MIN_PARES = 1


def comparar_correlacoes(comparacoes):
    soma, n_pares = 0.0, 0
    detalhes, por_coluna = [], []
    for identificacao, primeira, segunda in comparacoes:
        colunas = primeira.columns.intersection(segunda.columns)
        i, j = np.triu_indices(len(colunas), k=1)
        a = primeira.loc[colunas, colunas].to_numpy()[i, j]
        b = segunda.loc[colunas, colunas].to_numpy()[i, j]
        finitos = np.isfinite(a) & np.isfinite(b)
        diferencas = np.abs(a[finitos] - b[finitos])
        total = len(diferencas)
        detalhes.append({
            **identificacao, "colunas_comuns": len(colunas), "pares_finitos": total,
            "pares_indefinidos": len(a) - total,
            "diferenca_media": float(diferencas.mean()) if total else None,
        })
        soma += float(diferencas.sum())
        n_pares += total
        por_coluna.extend((pd.Series(diferencas, index=colunas.take(i[finitos]), dtype=float),
                           pd.Series(diferencas, index=colunas.take(j[finitos]), dtype=float)))

    escores = {"escore": None, "pares_finitos": n_pares, "comparacoes": detalhes, "desvios_por_coluna": {}}
    if not detalhes:
        return {**escores, "status": "nao_aplicavel", "motivo": "sem contraste de preparo aplicável"}
    if any(item["pares_finitos"] < MIN_PARES for item in detalhes):
        return {**escores, "status": "sem_estatisticas_comparaveis"}
    desvios = pd.concat(por_coluna).groupby(level=0, sort=False).mean()
    return {**escores, "status": "medido", "escore": 1 - soma / n_pares / 2,
            "desvios_por_coluna": desvios.to_dict()}


def medir_perturbacoes(amostras, treinar, preparos, contrastes):
    inicio = perf_counter()
    matrizes, falhas = {}, []
    for semente, amostra in amostras:
        for nome, construir in preparos.items():
            try:
                pronto = treinar(construir, amostra)
                matrizes[nome, semente] = pronto.corr(min_periods=MIN_OBSERVACOES)
            except Exception as erro:
                falhas.append({"plano": nome, "semente": semente,
                               "erro": f"{type(erro).__name__}: {erro}"})
                matrizes[nome, semente] = pd.DataFrame()

    sementes = [semente for semente, _ in amostras]
    ativo = next(iter(preparos))
    dados = comparar_correlacoes(
        ({"sementes": [a, b], "preparo": ativo}, matrizes[ativo, a], matrizes[ativo, b])
        for a, b in combinations(sementes, 2)
    )
    limpeza = comparar_correlacoes(
        ({"semente": s, "preparos": [ativo, outro]}, matrizes[ativo, s], matrizes[outro, s])
        for s in sementes for outro in contrastes
    )
    return {
        "equacao": EQUACAO, "min_observacoes_por_correlacao": MIN_OBSERVACOES,
        "min_pares_finitos_por_comparacao": MIN_PARES, "sementes": sementes,
        "linhas_por_reamostragem": [len(amostra) for _, amostra in amostras],
        "preparo": ativo, "contrastes": contrastes, "ajustes": len(matrizes),
        "falhas_de_ajuste": falhas, "dados": dados, "limpeza": limpeza,
        "tempo_segundos": perf_counter() - inicio,
    }
