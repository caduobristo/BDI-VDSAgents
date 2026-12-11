"""Verifica alterações locais de cada agente pelo ponto de entrada do sistema."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools.preprocessing import criar_preprocessador


RAIZ = Path(__file__).resolve().parents[1]


class ContratoAgentesTest(unittest.TestCase):
    def executar(self, modulo, alteracao, *opcoes, codigo=0):
        with TemporaryDirectory() as temp:
            projeto = Path(temp)
            for pacote in ("agents", "environment", "tools"):
                shutil.copytree(RAIZ / pacote, projeto / pacote, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy2(RAIZ / "main.py", projeto)
            agente = projeto / "agents" / modulo
            agente.write_text(agente.read_text(encoding="utf8") + alteracao, encoding="utf8")
            destino = projeto / "resultados"
            processo = subprocess.run(
                [sys.executable, "-X", "utf8", str(projeto / "main.py"), "--avaliacao-externa",
                 "--tamanho-amostra", "1000",
                 "--saida-externa", str(destino), *opcoes],
                cwd=RAIZ, capture_output=True, encoding="utf8", timeout=120,
            )
            self.assertEqual(processo.returncode, codigo, processo.stdout + processo.stderr)
            if codigo:
                return processo
            pasta, = destino.iterdir()
            relatorio = json.loads((pasta / "relatorio.json").read_text(encoding="utf8"))
            predicoes = pd.read_csv(pasta / "predicoes.csv", nrows=50).set_index("id")
        return processo.stdout, relatorio, predicoes

    def test_explore_define_preparo_sem_alterar_o_ambiente(self):
        log, relatorio, _ = self.executar("explore_agent.py", """

def preparar_por_mediana(dados):
    return criar_preprocessador(dados.drop(columns="CreditScore"), robusto=False).set_params(
        numericas__strategy="median",
    )


ExploreAgent.PREPARO_PADRAO = ("mediana_sem_credit_score", preparar_por_mediana)
""")
        self.assertIn("mediana_sem_credit_score", log)
        tentativa, = relatorio["historico_modelagem"]
        self.assertNotIn("CreditScore", tentativa["variaveis"])
        self.assertIn("Balance", tentativa["variaveis"])
        self.assertGreater(relatorio["linhas_teste_externo"], 0)

    def test_model_adiciona_terceiro_candidato_e_reajusta_seus_parametros(self):
        _, relatorio, predicoes = self.executar("model_agent.py", """

candidatos_originais = ModelAgent.criar_candidatos


def criar_candidatos_da_equipe(tarefa):
    candidatos = candidatos_originais(tarefa)
    candidatos["RandomForest"].set_params(max_depth=2)
    del candidatos["HistGradientBoosting"]
    candidatos["FlorestaDaEquipe"] = RandomForestClassifier(n_estimators=73, max_depth=6, random_state=42)
    return candidatos


ModelAgent.criar_candidatos = staticmethod(criar_candidatos_da_equipe)
""")
        pontuacoes = relatorio["selecao_interna"]["pontuacoes_por_modelo"]
        self.assertEqual(set(pontuacoes), {"RandomForest", "LogisticRegression", "FlorestaDaEquipe"})
        self.assertEqual(relatorio["modelo"], "FlorestaDaEquipe")

        dados = RAIZ / "data" / "bank_churn"
        treino = pd.read_csv(dados / "train.csv")
        teste = pd.read_csv(dados / "test.csv").set_index("id").loc[predicoes.index]
        entradas = treino.drop(columns=["id", "CustomerId", "Surname", "Exited"])
        preparo = criar_preprocessador(entradas, robusto=False)
        modelo = RandomForestClassifier(n_estimators=73, max_depth=6, random_state=42)
        modelo.fit(preparo.fit_transform(entradas), treino["Exited"])
        probabilidades = modelo.predict_proba(preparo.transform(teste[entradas.columns]))[:, 1]
        np.testing.assert_allclose(predicoes["probabilidade_classe_positiva"], probabilidades)

    def test_pcs_define_corte_e_model_define_utilidade(self):
        _, relatorio, _ = self.executar("model_agent.py", """

from agents.pcs_agent import PCSAgent


def utilidade_por_acuracia(auditoria, criterio):
    return (auditoria["metricas"]["accuracy"],)


PCSAgent.LIMIARES_PREVISIBILIDADE = {**PCSAgent.LIMIARES_PREVISIBILIDADE, "roc_auc": 0.80}
ModelAgent.utilidade = staticmethod(utilidade_por_acuracia)
""")
        tentativa, = relatorio["historico_modelagem"]
        self.assertEqual(tentativa["limiar_previsibilidade"], 0.80)
        self.assertTrue(all(modelo["aprovado"] for modelo in tentativa["modelos"].values()))
        self.assertGreater(tentativa["modelos"]["RandomForest"]["metricas"]["roc_auc"],
                           tentativa["modelos"]["LogisticRegression"]["metricas"]["roc_auc"])
        self.assertEqual(relatorio["modelo"], "LogisticRegression")

    def test_reprovacao_por_previsibilidade_aciona_selecao_de_variaveis(self):
        log, relatorio, predicoes = self.executar("pcs_agent.py", """

auditar_original = PCSAgent.auditar_predicoes_pcs


def auditar(self, dados, limiar_estabilidade, limite_tempo):
    if dados["plano"] == "todas_as_variaveis":
        for candidato in dados["models"].values():
            candidato["metricas"]["roc_auc"] = 0.50
            candidato["perturbation_stability"] = 1.0
    return auditar_original(self, dados, limiar_estabilidade, limite_tempo)


PCSAgent.auditar_predicoes_pcs = auditar
""", "--limiar-estabilidade-modelo", "0.95")
        primeira, segunda = relatorio["historico_modelagem"]
        self.assertEqual(primeira["causa"], "previsibilidade")
        self.assertIn("Troca de plano: todas_as_variaveis -> selecao_de_variaveis", log)
        self.assertNotIn("modelos_regularizados", log)
        self.assertEqual(segunda["plano"], "selecao_de_variaveis")
        self.assertEqual(len(segunda["variaveis"]), len(primeira["variaveis"]) // 2)
        self.assertLess(set(segunda["variaveis"]), set(primeira["variaveis"]))
        self.assertEqual(relatorio["modelo"], "LogisticRegression")

        dados = RAIZ / "data" / "bank_churn"
        treino = pd.read_csv(dados / "train.csv")
        teste = pd.read_csv(dados / "test.csv").set_index("id").loc[predicoes.index]
        entradas = treino.drop(columns=["id", "CustomerId", "Surname", "Exited"])
        preparo = criar_preprocessador(entradas, robusto=False)
        variaveis = segunda["variaveis"]
        modelo = LogisticRegression(max_iter=1000, random_state=42)
        modelo = make_pipeline(StandardScaler(), modelo).fit(preparo.fit_transform(entradas)[variaveis], treino["Exited"])
        esperado = modelo.predict_proba(preparo.transform(teste[entradas.columns])[variaveis])[:, 1]
        np.testing.assert_allclose(predicoes["probabilidade_classe_positiva"], esperado)

    def test_reprovacao_mista_aproveita_o_plano_regularizado_restante(self):
        _, relatorio, _ = self.executar("pcs_agent.py", """

auditar_original = PCSAgent.auditar_predicoes_pcs


def auditar(self, dados, limiar_estabilidade, limite_tempo):
    if dados["plano"] == "todas_as_variaveis":
        for candidato in dados["models"].values():
            candidato["metricas"]["roc_auc"] = 0.50
            candidato["perturbation_stability"] = 1.0
    elif dados["plano"] == "selecao_de_variaveis":
        for candidato in dados["models"].values():
            candidato["metricas"]["roc_auc"] = 0.90
            candidato["perturbation_stability"] = 1.0
        dados["models"]["RandomForest"]["tempo_treino_segundos"] = limite_tempo + 1
        dados["models"]["LogisticRegression"]["perturbation_stability"] = 0.50
        dados["models"]["HistGradientBoosting"]["perturbation_stability"] = 0.50
    return auditar_original(self, dados, limiar_estabilidade, limite_tempo)


PCSAgent.auditar_predicoes_pcs = auditar
""")
        primeira, segunda, terceira = relatorio["historico_modelagem"]
        self.assertEqual(primeira["causa"], "previsibilidade")
        self.assertEqual(segunda["plano"], "selecao_de_variaveis")
        self.assertEqual(segunda["modelos"]["RandomForest"]["causas"], ["computabilidade"])
        self.assertEqual(segunda["modelos"]["LogisticRegression"]["causas"], ["estabilidade"])
        self.assertEqual(segunda["causa"], "estabilidade")
        self.assertEqual(segunda["mensagem"], "replanejar_modelagem")
        self.assertEqual(terceira["plano"], "modelos_regularizados")
        self.assertEqual(relatorio["selecao_interna"]["status_pcs"], "CERTIFICADO")
        self.assertIn(relatorio["modelo"], terceira["aprovados"])

    def test_falha_no_treino_encerra_todos_os_agentes(self):
        processo = self.executar("model_agent.py", """

def criar_quebrado(tarefa):
    raise RuntimeError("erro proposital")


ModelAgent.criar_candidatos = staticmethod(criar_quebrado)
""", codigo=1)
        self.assertIn("Falha na modelagem: plano todas_as_variaveis: RuntimeError: erro proposital",
                      processo.stderr)
        self.assertIn("Modelagem interrompida por ModelAgent", processo.stdout)
        self.assertNotIn("Status da Certificação PCS:", processo.stdout)
