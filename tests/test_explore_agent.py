"""Verifica as decisões de preparo e o isolamento do perfil."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.base import clone

from agents.explore_agent import ExploreAgent
from environment.ds_environment import DataScienceEnv
from tools.exploration import validar_metadados
from tools.preprocessing import criar_preprocessador_por_perfil


class ExploreAgentTest(unittest.TestCase):
    def test_dados_sem_metadados_escolhem_imputacao_pelo_perfil(self):
        treino = pd.DataFrame({
            "poucos_nulos": [0, 1, 2, 3, 4, 5, 6, 7, 8, np.nan],
            "muitos_nulos": [0, 1, 1, 1, 2, 2, 2, 8, np.nan, np.nan],
            "extremos": [0, 1, 2, 3, 4, 5, 6, 7, 90, np.nan],
            "grupo": ["A", "B", None, "A", "B", "A", "A", "A", "A", "A"],
            "constante": [4] * 10,
        })
        decisoes = ExploreAgent.decidir_preparo(treino, treino.index.to_series(), "regressao", {})
        acoes = {col: d["acao"] for col, d in decisoes.items()}
        self.assertEqual(acoes, {"poucos_nulos": "media", "muitos_nulos": "mediana", "extremos": "mediana",
                                 "grupo": "moda", "constante": "excluir"})
        self.assertEqual(decisoes["extremos"]["perfil"]["extremos_iqr"], 1)
        self.assertEqual(decisoes["extremos"]["perfil"]["proporcao_ausentes"], 0.1)
        pronto = criar_preprocessador_por_perfil(treino, acoes, {}).fit_transform(treino)
        self.assertEqual(pronto.loc[9, "poucos_nulos"], 4)
        self.assertEqual(pronto.loc[9, "muitos_nulos"], 1.5)
        self.assertEqual(pronto.loc[9, "extremos"], 4)
        self.assertEqual(pronto.loc[2, "grupo_B"], 0)
        self.assertNotIn("constante", pronto)
        self.assertFalse(pronto.isna().any().any())

        contingencia = criar_preprocessador_por_perfil(treino, acoes, {}, robusto=True).fit(treino)
        self.assertEqual(contingencia.named_transformers_["knn_iqr"].feature_names_in_.tolist(),
                         ["poucos_nulos", "muitos_nulos", "extremos"])

    def test_preserva_alertas_sem_excluir_id_e_proxy_ambiguos(self):
        alvo = pd.Series([0, 1] * 20)
        treino = pd.DataFrame({"sequencia": range(40), "sinal": alvo.map({0: "A", 1: "B"})})
        decisoes = ExploreAgent.decidir_preparo(treino, alvo, "classificacao", {})
        self.assertIn("possível ID", decisoes["sequencia"]["alertas"][0])
        self.assertIn("possível proxy", decisoes["sinal"]["alertas"][0])
        self.assertIn("n=40", decisoes["sinal"]["alertas"][0])
        self.assertEqual(decisoes["sequencia"]["acao"], "media")
        self.assertEqual(decisoes["sinal"]["acao"], "moda")

    def test_missing_e_calendario_preservam_indice_e_esquema_no_reajuste(self):
        treino = pd.DataFrame({"item": ["A", None, "A"], "dia": ["31/01/2024", "erro", "02/03/2024"]},
                              index=[7, 2, 5])
        metadados = {"item": {"tipo": "categorica", "ausencia": "informativa"},
                     "dia": {"tipo": "data", "formato": "%d/%m/%Y"}}
        decisoes = ExploreAgent.decidir_preparo(treino, treino.index.to_series(), "regressao", metadados)
        self.assertEqual(decisoes["dia"]["perfil"]["invalidos"], 1)
        self.assertEqual(decisoes["dia"]["perfil"]["ausentes"], 0)
        preparo = criar_preprocessador_por_perfil(treino, {c: d["acao"] for c, d in decisoes.items()}, metadados)
        pronto = preparo.fit_transform(treino)
        self.assertTrue(pronto.index.equals(treino.index))
        self.assertEqual(pronto["item_Missing"].tolist(), [0, 1, 0])
        self.assertEqual(pronto["dia_mes"].tolist(), [1, 2, 3])
        self.assertEqual(pronto.loc[5, "dia_dia_da_semana"], 5)
        validacao = pd.DataFrame({"item": [None, "Nova"], "dia": ["30/02/2024", "03/06/2024"]}, index=[11, 42])
        transformado = preparo.transform(validacao)
        self.assertEqual(transformado["dia_mes"].tolist(), [2, 6])
        self.assertEqual(transformado["item_Missing"].tolist(), [1, 0])
        reajuste = clone(preparo).fit_transform(pd.concat([treino, validacao]))
        self.assertTrue(reajuste.columns.equals(pronto.columns))

    def test_perfil_recebe_apenas_treino_interno(self):
        env = DataScienceEnv("TesteExploracao", alvo="Exited")
        env.carregar_dataset("ExploreAgent", "data/bank_churn/train.csv", sample_size=100,
                             metadados={"CustomerId": {"papel": "identificador"}, "Surname": {"papel": "ignorar"}})
        env.raw_test.loc[:, "Balance"] = np.nan
        X, y, tarefa, metadados, ignoradas = env.obter_dados_exploracao("ExploreAgent")
        self.assertTrue(X.index.equals(env.raw_data.index))
        self.assertTrue(X.index.intersection(env.raw_test.index).empty)
        self.assertEqual(set(ignoradas), {"id", "CustomerId", "Surname"})
        perfil = ExploreAgent.decidir_preparo(X, y, tarefa, metadados)["Balance"]["perfil"]
        self.assertEqual(perfil["ausentes"], 0)

    def test_texto_exclusivo_da_validacao_nao_muda_tipo_inferido_no_treino(self):
        base = pd.DataFrame({"medida": [str(n) for n in range(12)], "alvo": range(12)})
        env = DataScienceEnv("TesteTipoTreino", alvo="alvo", tarefa="regressao")
        with TemporaryDirectory() as diretorio:
            caminho = Path(diretorio) / "treino.csv"
            base.to_csv(caminho, index=False)
            env.carregar_dataset("ExploreAgent", caminho)
            base.loc[env.raw_test.index[0], "medida"] = "texto na validação"
            base.to_csv(caminho, index=False)
            env.carregar_dataset("ExploreAgent", caminho)

        X, y, tarefa, metadados, _ = env.obter_dados_exploracao("ExploreAgent")
        decisao = ExploreAgent.decidir_preparo(X, y, tarefa, metadados)["medida"]
        self.assertEqual(decisao["perfil"]["tipo"], "numerica")
        self.assertEqual(decisao["perfil"]["invalidos"], 0)
        self.assertEqual(decisao["acao"], "media")

    def test_rejeita_metadados_incompativeis_com_o_csv(self):
        for regras in ({"x": {"tipo": "data"}}, {"alvo": {}}, {"ausente": {}},
                       {"x": {"tipo": "numerica", "ausencia": "informativa"}}):
            with self.subTest(regras=regras), self.assertRaises(ValueError):
                validar_metadados(regras, ["x", "alvo"], "alvo")
