"""Verifica as decisões de preparo e o isolamento do perfil."""

import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone

from agents.explore_agent import ExploreAgent
from environment.ds_environment import DataScienceEnv
from tools.comparar_preparos import comparar_imputacoes
from tools.exploration import validar_metadados
from tools.modeling import avaliar_modelos
from tools.preprocessing import ModaComMissing, criar_preprocessador_por_perfil, criar_tratamento_numerico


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

    def test_colinearidade_exige_pares_completos_e_preserva_variaveis(self):
        base = np.arange(40, dtype=float)
        treino = pd.DataFrame({"base": base, "inversa": -2 * base, "poucos_pares": base * 2,
                               "constante": 5})
        treino.loc[:7, "inversa"] = np.nan
        treino.loc[:8, "poucos_pares"] = np.nan
        alvo = pd.Series([0, 1] * 20)
        decisoes = ExploreAgent.decidir_preparo(treino, alvo, "classificacao", {})
        alertas = [alerta for d in decisoes.values() for alerta in d["alertas"] if "colinearidade" in alerta]
        alerta, = alertas
        self.assertIn("'inversa'", alerta)
        self.assertIn("r=-1.0000", alerta)
        self.assertIn("n=32/40", alerta)
        for coluna in ("base", "inversa", "poucos_pares"):
            self.assertNotEqual(decisoes[coluna]["acao"], "excluir")

    def test_tratamentos_numericos_podem_ser_aplicados_separadamente(self):
        treino = pd.DataFrame({"valor": [0, 1, 2, 3, 4, 5, np.nan], "esparsa": [0, 0, 0, 0, 0, 4, 0]})
        validacao = pd.DataFrame({"valor": [100, np.nan], "esparsa": [10, np.nan]}, index=[10, 11])

        extremos = clone(criar_tratamento_numerico(limitar_extremos=True)).fit(treino).transform(validacao)
        self.assertEqual(extremos.loc[10, "valor"], 7.5)
        self.assertEqual(extremos.loc[10, "esparsa"], 10)
        self.assertTrue(pd.isna(extremos.loc[11, "valor"]))

        imputados = criar_tratamento_numerico(imputacao="mediana").fit(treino).transform(validacao)
        self.assertEqual(imputados.loc[10, "valor"], 100)
        self.assertEqual(imputados.loc[11, "valor"], 2.5)

        escala = criar_tratamento_numerico(padronizar=True).fit(treino).transform(validacao)
        self.assertAlmostEqual(escala.loc[10, "valor"], (100 - 2.5) / treino["valor"].std(ddof=0))
        self.assertTrue(pd.isna(escala.loc[11, "valor"]))

    def test_tratamento_direcionado_preserva_as_demais_colunas(self):
        treino = pd.DataFrame({"alvo_do_diagnostico": [0, 1, 2, 3, 4, 5], "outra": [0, 1, 2, 3, 4, 5]})
        validacao = pd.DataFrame({"alvo_do_diagnostico": [100], "outra": [100]})
        acoes = {"alvo_do_diagnostico": "media", "outra": "media"}
        preparo = criar_preprocessador_por_perfil(treino, acoes, {}, limitar_colunas=("alvo_do_diagnostico",))
        valores = clone(preparo).fit(treino).transform(validacao)
        self.assertEqual(valores.loc[0, "alvo_do_diagnostico"], 7.5)
        self.assertEqual(valores.loc[0, "outra"], 100)

    def test_moda_preserva_missing_em_reamostragem_sem_categorias_observadas(self):
        dados = pd.DataFrame({"vazia": [None, None, None], "observada": ["A", None, "A"]})
        preparo = criar_preprocessador_por_perfil(dados, {"vazia": "Missing", "observada": "Missing"}, {})
        preparo.set_params(Missing__simpleimputer=ModaComMissing())
        transformados = preparo.fit_transform(dados)
        self.assertEqual(list(transformados["vazia_Missing"]), [1, 1, 1])
        self.assertEqual(list(transformados["observada_A"]), [1, 1, 1])

    def test_comparacao_mantem_modelo_particao_e_codificacao(self):
        env = DataScienceEnv("TesteComparacaoPreparo", alvo="SalePrice", tarefa="regressao", semente=13)
        env.carregar_dataset("TesteComparacaoPreparo", "data/ames_houses/train.csv", sample_size=200,
                             metadados={"Order": {"papel": "identificador"},
                                        "Alley": {"tipo": "categorica", "ausencia": "informativa"}})
        with patch("tools.comparar_preparos.avaliar_modelos", wraps=avaliar_modelos) as avaliar:
            resultado = comparar_imputacoes(env, "RandomForest")

        moda, explicita = avaliar.call_args_list
        for chamada in (moda, explicita):
            self.assertTrue(chamada.args[1].index.equals(env.raw_data.index))
            self.assertTrue(chamada.args[3].index.equals(env.raw_test.index))
            self.assertEqual(chamada.kwargs["candidatos"]["RandomForest"].random_state, 13)
        self.assertTrue(moda.args[1].columns.equals(explicita.args[1].columns))
        self.assertEqual(moda.args[1]["Alley_Missing"].sum(), 0)
        self.assertEqual(explicita.args[1]["Alley_Missing"].sum(), resultado["ausentes_treino"]["Alley"])
        self.assertEqual(list(resultado["condicoes"]), ["moda", "Missing"])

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

    def test_codigos_categoricos_preservam_a_codificacao_entre_csvs(self):
        treino = pd.read_csv(StringIO("codigo,rotulo\n1,A\n2,B\n,C\n1,D\n"))
        teste = pd.read_csv(StringIO("codigo,rotulo\n1,A\n2,B\n3,C\n"))

        for estrategia in ("moda", "Missing"):
            with self.subTest(estrategia=estrategia):
                preparo = criar_preprocessador_por_perfil(treino, {"codigo": estrategia}, {})
                ajustado = preparo.fit_transform(treino)
                externo = clone(preparo).fit(treino).transform(teste)
                pd.testing.assert_frame_equal(ajustado.iloc[:2], externo.iloc[:2])
                self.assertNotEqual(externo.iloc[0].tolist(), externo.iloc[1].tolist())

    def test_codigos_textuais_preservam_zeros_e_pontos(self):
        treino = pd.DataFrame({"codigo": ["01", "1", "1.0", None]})
        preparo = criar_preprocessador_por_perfil(treino, {"codigo": "Missing"}, {})
        codificado = preparo.fit_transform(treino)

        self.assertEqual(codificado.columns.tolist(), ["codigo_01", "codigo_1", "codigo_1.0", "codigo_Missing"])
        np.testing.assert_array_equal(codificado.to_numpy(), np.eye(4))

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
