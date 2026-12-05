"""Verifica a origem das linhas e o isolamento do teste nos dois planos."""
import unittest

import pandas as pd
from sklearn.preprocessing import FunctionTransformer

from environment.ds_environment import DataScienceEnv
from agents.explore_agent import ExploreAgent
from agents.model_agent import ModelAgent, PLANO_COMPLETO, PLANO_REDUZIDO
from tools.estabilidade_preparo import comparar_correlacoes


class ParticoesTest(unittest.TestCase):
    def test_correlacoes_alinham_nomes_e_excluem_diagonal_e_indefinidos(self):
        esquerda = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3], "c": [0, 0, 0], "d": [3, 1, 2]})
        direita = pd.DataFrame({"b": [3, 2, 1], "c": [0, 0, 0], "a": [1, 2, 3], "e": [3, 1, 2]})
        resultado = comparar_correlacoes([({}, esquerda.corr(), direita.corr())])
        self.assertEqual(resultado["escore"], 0.0)
        comparacao, = resultado["comparacoes"]
        self.assertEqual(comparacao["colunas_comuns"], 3)
        self.assertEqual(comparacao["pares_finitos"], 1)
        self.assertEqual(comparacao["pares_indefinidos"], 2)

    def test_auditoria_reajusta_preparos_nas_mesmas_reamostragens_do_treino(self):
        env = DataScienceEnv("TesteAuditoria", alvo="Exited", ignorar=["id", "CustomerId", "Surname"])
        env.carregar_dataset("ExploreAgent", "data/bank_churn/train.csv", sample_size=1000)
        ajustes = {"media": [], "mediana": []}

        def construir(estrategia, features):
            ajustes[estrategia].append(features.index)
            return FunctionTransformer(lambda x: x[["Age", "CreditScore"]].fillna(0))

        env.aplicar_preparo("ExploreAgent", "media", lambda x: construir("media", x), alternativas={
            "mediana": {"construir": lambda x: construir("mediana", x), "mudancas": {"Age": "mediana"}},
        })
        env.raw_test.loc[:, "Age"] = -999
        medicao = env.medir_estabilidade_preparo("PCSAgent")
        self.assertEqual(medicao["sementes"], [42, 59, 76])
        self.assertEqual(medicao["ajustes"], 6)
        self.assertEqual(medicao["limpeza"]["escore"], 1.0)
        self.assertEqual(len(ajustes["media"]), 4)
        self.assertEqual(len(ajustes["mediana"]), 3)
        for ativa, alternativa in zip(ajustes["media"][1:], ajustes["mediana"], strict=True):
            self.assertTrue(ativa.equals(alternativa))
            self.assertTrue(ativa.isin(env.raw_data.index).all())
            self.assertTrue(ativa.intersection(env.raw_test.index).empty)

    def test_plano_reduzido_seleciona_variaveis_somente_no_treino(self):
        env = DataScienceEnv("TesteSelecao", alvo="Exited", ignorar=["id", "CustomerId", "Surname"])
        env.carregar_dataset("ExploreAgent", "data/bank_churn/train.csv", sample_size=1000)
        env.aplicar_preparo("ExploreAgent", *ExploreAgent.PREPARO_PADRAO)
        env.gerar_perturbacoes_bootstrap("PCSAgent")
        candidatos = ModelAgent.criar_candidatos(env.tarefa)
        inicial = env.treinar_e_avaliar_hipoteses("ModelAgent", PLANO_REDUZIDO, candidatos,
                                                selecionar=ModelAgent.selecionar_variaveis)
        env.raw_test["Age"] = 0
        env.raw_test["Exited"] = 1 - env.raw_test["Exited"]
        alterado = env.treinar_e_avaliar_hipoteses("ModelAgent", PLANO_REDUZIDO, candidatos,
                                                 selecionar=ModelAgent.selecionar_variaveis)
        self.assertEqual(inicial["variaveis"], alterado["variaveis"])

    def test_teste_reservado_nos_dois_planos(self):
        env = DataScienceEnv("TesteParticoes", alvo="Exited", ignorar=["id", "CustomerId", "Surname"])
        env.carregar_dataset("ExploreAgent", "data/bank_churn/train.csv", sample_size=1000)
        treino, teste = env.raw_data.index, env.raw_test.index
        self.assertEqual((len(treino), len(teste)), (750, 250))
        self.assertTrue(treino.intersection(teste).empty)
        original = env.raw_test.copy()

        for plano in (ExploreAgent.PREPARO_PADRAO, ExploreAgent.PREPARO_CONTINGENCIA):
            with self.subTest(plano=plano[0]):
                env.raw_test = original.copy()
                env.aplicar_preparo("ExploreAgent", *plano)
                esperado = env.processed_data.copy()
                self.assertTrue(esperado.index.equals(treino))

                # Valores presentes apenas no teste não podem alterar o treino.
                env.raw_test["Balance"] = 1e12
                env.raw_test["Geography"] = "Categoria exclusiva do teste"
                env.aplicar_preparo("ExploreAgent", *plano)
                pd.testing.assert_frame_equal(esperado, env.processed_data)
                self.assertFalse(any("exclusiva" in col for col in esperado.columns))

                env.gerar_perturbacoes_bootstrap("PCSAgent")
                self.assertEqual(len(env.perturbed_datasets), 3)
                for amostra in env.perturbed_datasets:
                    self.assertTrue(amostra.index.isin(treino).all())
                    self.assertTrue(amostra.index.intersection(teste).empty)

                resultado = env.treinar_e_avaliar_hipoteses(
                    "ModelAgent", PLANO_COMPLETO, ModelAgent.criar_candidatos(env.tarefa),
                )
                self.assertEqual(resultado["test_sample_size"], len(teste))

    def test_semente_muda_particao_e_modelos(self):
        indices = {}
        for numero, semente in enumerate((42, 42, 43)):
            env = DataScienceEnv(f"TesteSemente{numero}", alvo="Exited", ignorar=["id", "CustomerId", "Surname"],
                                 semente=semente)
            env.carregar_dataset("ExploreAgent", "data/bank_churn/train.csv", sample_size=1000)
            indices.setdefault(semente, []).append(env.raw_test.index)
        self.assertTrue(indices[42][0].equals(indices[42][1]))
        self.assertFalse(indices[42][0].equals(indices[43][0]))

        candidatos = ModelAgent.aplicar_semente(ModelAgent.criar_candidatos("classificacao"), 7)
        self.assertEqual(candidatos["RandomForest"].random_state, 7)
        self.assertEqual(candidatos["LogisticRegression"].get_params()["logisticregression__random_state"], 7)
