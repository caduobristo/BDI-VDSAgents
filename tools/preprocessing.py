"""Pré-processamento ajustado no treino para os planos do ExploreAgent."""
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from tools.exploration import categorias_como_texto, ler_datas


class LimitadorIQR(TransformerMixin, BaseEstimator):
    """Limita extremos usando os quartis do treino."""

    def fit(self, X, y=None):
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        spread = (1.5 * (q3 - q1)).replace(0, np.nan)
        self.lower_, self.upper_ = q1 - spread, q3 + spread
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def transform(self, X):
        return X.clip(self.lower_, self.upper_, axis="columns")

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class ModaComMissing(TransformerMixin, BaseEstimator):
    """Usa Missing quando a reamostragem fica sem categorias observadas."""

    def fit(self, X, y=None):
        self.preenchimento_ = X.mode().reindex([0]).iloc[0].fillna("Missing")
        self.feature_names_in_ = X.columns.to_numpy()
        return self

    def transform(self, X):
        return X.fillna(self.preenchimento_)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class RobustNumericImputer(TransformerMixin, BaseEstimator):
    """Compõe a contingência e devolve os valores à escala original."""

    def fit(self, X, y=None):
        self.preparo_ = criar_tratamento_numerico(imputacao="knn", limitar_extremos=True, padronizar=True)
        self.preparo_.fit(X)
        self.feature_names_in_ = self.preparo_.feature_names_in_
        return self

    def transform(self, X):
        escalados = self.preparo_.transform(X)
        values = self.preparo_.named_steps["escala"].inverse_transform(escalados)
        # Colunas inteiramente vazias no treino não têm escala estimável.
        return pd.DataFrame(values, index=X.index, columns=X.columns).fillna(0.0)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def criar_preprocessador(features: pd.DataFrame, robusto: bool) -> ColumnTransformer:
    numericas = features.select_dtypes(include="number").columns.tolist()
    categoricas = [col for col in features if col not in numericas]
    remover_referencia = bool(numericas) or any(features[col].nunique() > 1 for col in categoricas)
    numeric = RobustNumericImputer() if robusto else SimpleImputer(
        strategy="mean", keep_empty_features=True
    )
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent", keep_empty_features=True),
        OneHotEncoder(
            drop="first" if remover_referencia else None,
            handle_unknown="ignore", sparse_output=False,
        ),
    )
    return ColumnTransformer(
        [("numericas", numeric, numericas), ("categoricas", categorical, categoricas)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def normalizar_numericas(dados):
    return dados.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def criar_tratamento_numerico(*, imputacao=None, limitar_extremos=False, padronizar=False):
    """Compõe conversão, limites por IQR, escala e imputação selecionados."""
    etapas = [("conversao", FunctionTransformer(normalizar_numericas, feature_names_out="one-to-one"))]
    if limitar_extremos:
        etapas.append(("extremos", LimitadorIQR()))
    if padronizar:
        etapas.append(("escala", StandardScaler()))
    if imputacao in ("media", "mediana"):
        estrategia = "mean" if imputacao == "media" else "median"
        etapas.append(("imputacao", SimpleImputer(strategy=estrategia, keep_empty_features=True)))
    elif imputacao == "knn":
        etapas.append(("imputacao", KNNImputer(n_neighbors=5, keep_empty_features=True)))
    elif imputacao is not None:
        raise ValueError("Imputação numérica inválida. Use media, mediana ou knn.")
    return Pipeline(etapas).set_output(transform="pandas")


def normalizar_categoricas(dados):
    return dados.apply(categorias_como_texto).astype(object).where(dados.notna(), np.nan)


def nomes_calendario(transformador, colunas):
    return [f"{colunas[0]}_{atributo}" for atributo in ("mes", "dia", "dia_da_semana")]


def extrair_calendario(dados, formato):
    datas = ler_datas(dados.iloc[:, 0], formato).dt
    return pd.DataFrame(
        np.column_stack([datas.month, datas.day, datas.day_of_week]),
        index=dados.index, columns=nomes_calendario(None, dados.columns),
    )


def criar_preprocessador_por_perfil(features, acoes, metadados, *, robusto=False, limitar_colunas=()):
    grupos = defaultdict(list)
    for coluna, acao in acoes.items():
        if robusto and acao in ("media", "mediana"):
            acao = "knn_iqr"
        elif acao in ("media", "mediana") and coluna in limitar_colunas:
            acao = f"{acao}_iqr"
        grupos[acao].append(coluna)

    transformadores = []
    numeros = ("media", "mediana", "knn_iqr", "media_iqr", "mediana_iqr")
    for estrategia in numeros:
        if grupos[estrategia]:
            imputacao, _, extremos = estrategia.partition("_")
            numerico = (RobustNumericImputer() if estrategia == "knn_iqr" else
                        criar_tratamento_numerico(imputacao=imputacao, limitar_extremos=bool(extremos)))
            transformadores.append((estrategia, numerico, grupos[estrategia]))

    for estrategia in ("moda", "Missing"):
        colunas = grupos[estrategia]
        if not colunas:
            continue
        niveis = [set(categorias_como_texto(features[coluna]).dropna()) for coluna in colunas]
        explicita = estrategia == "Missing"
        imputador = SimpleImputer(strategy="constant", fill_value="Missing") if explicita else SimpleImputer(
            strategy="most_frequent", keep_empty_features=True,
        )
        categorias = [sorted(cat | {"Missing"}) if explicita else sorted(cat) or [0] for cat in niveis]
        retirar_referencia = not explicita and all(len(cat) > 1 for cat in categorias)
        transformadores.append((estrategia, make_pipeline(
            FunctionTransformer(normalizar_categoricas, feature_names_out="one-to-one"), imputador,
            OneHotEncoder(categories=categorias, drop="first" if retirar_referencia else None,
                          handle_unknown="ignore", sparse_output=False),
        ), colunas))

    for indice, coluna in enumerate(grupos["calendario"]):
        transformadores.append((f"calendario_{indice}", make_pipeline(
            FunctionTransformer(extrair_calendario, kw_args={"formato": metadados[coluna]["formato"]},
                                feature_names_out=nomes_calendario),
            SimpleImputer(strategy="median", keep_empty_features=True),
        ), [coluna]))

    return ColumnTransformer(transformadores, verbose_feature_names_out=False).set_output(transform="pandas")
