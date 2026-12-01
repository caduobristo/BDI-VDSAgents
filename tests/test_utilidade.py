"""Verifica a auditoria por modelo do PCSAgent e a escolha por utilidade do ModelAgent."""
from types import SimpleNamespace
import unittest

from agents.model_agent import ModelAgent
from agents.pcs_agent import PCSAgent


def predicoes(**modelos):
    return {
        "models": {
            nome: {"metricas": {"accuracy": acc}, "perturbation_stability": est, "tempo_treino_segundos": tempo}
            for nome, (acc, est, tempo) in modelos.items()
        },
        "primary_metric": "accuracy", "elapsed_time_seconds": 1.0, "inter_model_agreement": 0.9,
        "plano": "todas_as_variaveis", "variaveis": ["x"],
    }


def auditar(dados, limite=30.0):
    pcs = SimpleNamespace(LIMIARES_PREVISIBILIDADE=PCSAgent.LIMIARES_PREVISIBILIDADE)
    certificado = PCSAgent.auditar_predicoes_pcs(pcs, dados, 0.80, limite_tempo=limite)
    certificado["historico_modelagem"] = [certificado["auditoria"]]
    return certificado


def escolher(certificado):
    model = SimpleNamespace(utilidade=ModelAgent.utilidade)
    model.escolher_modelo = lambda aprovados, criterio: ModelAgent.escolher_modelo(model, aprovados, criterio)
    return ModelAgent.aplicar_escolha(model, certificado)


class UtilidadeTest(unittest.TestCase):
    def test_pcs_so_aprova_e_model_escolhe(self):
        certificado = auditar(predicoes(A=(0.80, 0.90, 1.0), B=(0.85, 0.90, 2.0)))
        self.assertEqual(certificado["aprovados"], ["A", "B"])
        self.assertIsNone(certificado["best_hypothesis"])
        escolher(certificado)
        self.assertEqual(certificado["best_hypothesis"], "B")
        self.assertEqual(certificado["historico_modelagem"][-1]["modelo_selecionado"], "B")
        self.assertEqual(certificado["predictability"], {"accuracy": 0.85, "verified": True})
        self.assertEqual(certificado["computability"]["selected_training_time_seconds"], 2.0)

    def test_empate_decide_por_estabilidade_e_depois_tempo(self):
        certificado = escolher(auditar(predicoes(A=(0.85, 0.90, 1.0), B=(0.85, 0.95, 2.0))))
        self.assertEqual(certificado["best_hypothesis"], "B")
        certificado = escolher(auditar(predicoes(A=(0.85, 0.90, 2.0), B=(0.85, 0.90, 1.0))))
        self.assertEqual(certificado["best_hypothesis"], "B")

    def test_tempo_reprova_somente_o_modelo_lento(self):
        certificado = escolher(auditar(predicoes(Lento=(0.90, 0.95, 5.0), Rapido=(0.80, 0.90, 0.1)), limite=1.0))
        lento = certificado["auditoria"]["modelos"]["Lento"]
        self.assertEqual(lento["causas"], ["computabilidade"])
        self.assertEqual(certificado["aprovados"], ["Rapido"])
        self.assertEqual(certificado["best_hypothesis"], "Rapido")

    def test_sem_aprovados_nao_escolhe(self):
        certificado = escolher(auditar(predicoes(A=(0.50, 0.90, 1.0))))
        self.assertEqual(certificado["status"], "REPROVADO")
        self.assertIsNone(certificado["best_hypothesis"])
        self.assertEqual(certificado["predictability"], {"verified": False})
