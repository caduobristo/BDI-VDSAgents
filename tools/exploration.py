"""Metadados declarados e evidências calculadas no treino interno."""

from math import ceil

import numpy as np
import pandas as pd


def validar_metadados(metadados, colunas, alvo):
    if not isinstance(metadados, dict):
        raise ValueError("Os metadados devem ser um objeto JSON indexado por coluna.")
    for coluna, regra in metadados.items():
        if coluna == alvo or coluna not in colunas:
            raise ValueError(f"Metadados para '{coluna}' exigem uma coluna de entrada do CSV.")
        if not isinstance(regra, dict) or set(regra) - {"papel", "tipo", "ausencia", "formato"}:
            raise ValueError(f"Metadados inválidos em '{coluna}'. Campos: papel, tipo, ausencia e formato.")
        papel, tipo = regra.get("papel", "variavel"), regra.get("tipo")
        ausencia, formato = regra.get("ausencia", "desconhecida"), regra.get("formato")
        if papel not in ("variavel", "identificador", "ignorar"):
            raise ValueError(f"Papel inválido em '{coluna}'. Use variavel, identificador ou ignorar.")
        if tipo not in (None, "numerica", "categorica", "data"):
            raise ValueError(f"Tipo inválido em '{coluna}'. Use numerica, categorica ou data.")
        if ausencia not in ("desconhecida", "informativa"):
            raise ValueError(f"Ausência inválida em '{coluna}'. Use desconhecida ou informativa.")
        if ausencia == "informativa" and tipo != "categorica":
            raise ValueError(f"Ausência informativa em '{coluna}' exige o tipo categorica.")
        if tipo == "data" and (not isinstance(formato, str) or not formato.strip()):
            raise ValueError(f"Informe o formato da data em '{coluna}'.")
        if tipo != "data" and "formato" in regra:
            raise ValueError(f"O campo formato em '{coluna}' exige o tipo data.")


def ler_datas(valores, formato):
    return pd.to_datetime(valores.astype("string"), format=formato, errors="coerce", utc=True)


def categorias_como_texto(valores):
    textos = valores.astype("string")
    tipo = pd.api.types.infer_dtype(valores, skipna=True)
    if tipo in {"floating", "mixed-integer-float", "mixed-integer", "mixed"}:
        def codigo_inteiro(valor):
            if isinstance(valor, (float, np.floating)) and np.isfinite(valor) and valor.is_integer():
                return str(int(valor))
            return None

        inteiros = valores.map(codigo_inteiro)
        textos = textos.where(inteiros.isna(), inteiros)
    return textos


def perfil_coluna(valores, regra):
    tipo = regra.get("tipo")
    if tipo is None:
        numerica = pd.api.types.is_numeric_dtype(valores)
        if not numerica and valores.notna().any():
            numerica = pd.to_numeric(valores.dropna(), errors="coerce").notna().all()
        tipo = "numerica" if numerica and not pd.api.types.is_bool_dtype(valores) else "categorica"
    if tipo == "numerica":
        observados = pd.to_numeric(valores, errors="coerce").replace([np.inf, -np.inf], np.nan)
    elif tipo == "data":
        observados = ler_datas(valores, regra["formato"])
    else:
        observados = categorias_como_texto(valores)

    n = len(valores)
    presentes = observados.dropna()
    cardinalidade = presentes.nunique()
    perfil = {
        "tipo_csv": str(valores.dtype), "tipo": tipo, "cardinalidade": cardinalidade,
        "constante": cardinalidade == 1, "ausentes": int(valores.isna().sum()),
        "proporcao_ausentes": float(valores.isna().mean()),
        "invalidos": int((valores.notna() & observados.isna()).sum()),
        "proporcao_sem_valor": (n - len(presentes)) / n,
        "observados": len(presentes), "unicidade": cardinalidade / max(1, len(presentes)),
    }
    if tipo == "numerica" and len(presentes):
        q1, mediana, q3 = presentes.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        limites = (q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        extremos = ~presentes.between(*limites)
        minimo, maximo = presentes.min(), presentes.max()
        inteiros = bool(np.equal(presentes, np.floor(presentes)).all())
        perfil.update(
            quantis={"q1": q1, "mediana": mediana, "q3": q3}, iqr=iqr,
            extremos_iqr=int(extremos.sum()), proporcao_extremos_iqr=float(extremos.mean()),
            minimo=minimo, maximo=maximo,
            ocupacao_intervalo=cardinalidade / (int(maximo) - int(minimo) + 1) if inteiros else None,
        )
    return perfil, observados


def associacao_com_alvo(valores, alvo, tarefa):
    pares = pd.concat([valores.rename("variavel"), alvo.rename("alvo")], axis=1).dropna()
    x, y = pares["variavel"], pares["alvo"]
    if len(pares) < 30 or len(pares) < 0.8 * len(alvo) or min(x.nunique(), y.nunique()) < 2:
        return None
    if tarefa == "classificacao" and x.nunique() <= 2 * y.nunique():
        tabela = pd.crosstab(x, y)
        pureza = min(tabela.max(axis=0).sum(), tabela.max(axis=1).sum()) / len(pares)
        return "pureza_bidirecional", float(pureza), len(pares)
    if pd.api.types.is_numeric_dtype(x) and (tarefa == "regressao" or y.nunique() == 2):
        y = y if tarefa == "regressao" else pd.Series(pd.factorize(y)[0], index=y.index)
        return "pearson_absoluto", abs(float(x.corr(y))), len(pares)
    return None


def correlacoes_extremas(numericas, *, limiar, minimo_pares, cobertura):
    """Retorna pares numéricos com Pearson alto em registros completos."""
    if len(numericas) < 2:
        return
    dados = pd.DataFrame(numericas)
    minimo = max(minimo_pares, ceil(cobertura * len(dados)))
    correlacoes = dados.corr(min_periods=minimo)
    fortes = np.triu(correlacoes.abs().to_numpy() >= limiar, k=1)
    for i, j in zip(*np.nonzero(fortes)):
        primeira, segunda = dados.columns[[i, j]]
        n = int(dados[[primeira, segunda]].notna().all(axis=1).sum())
        yield primeira, segunda, float(correlacoes.iat[i, j]), n
