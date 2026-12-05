"""Exercita os três agentes MASPY pelo ponto de entrada do projeto."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class FluxoAgentesTest(unittest.TestCase):
    def executar(self, *args):
        return subprocess.run(
            [sys.executable, "-X", "utf8", "main.py", *args],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            encoding="utf-8",
            timeout=60,
        )

    def verificar_entrega(self, resultado):
        log = resultado.stdout
        self.assertEqual(resultado.returncode, 0, log + resultado.stderr)
        treino = "Iniciando treinamento de hipóteses concorrentes"
        self.assertEqual(log.count(treino), 1, log)
        self.assertIn("Agent:ModelAgent", log)
        self.assertLess(log.index("Environment DataScienceEnv created"), log.index("Executando Plano A"))
        for evento in ("Autorização para modelagem recebida", "Matriz de features aprovadas recebida"):
            self.assertIn(evento, log)
            self.assertLess(log.index(evento), log.index(treino))
        self.assertEqual(log.count("Status da Certificação PCS:"), 1, log)
        self.assertLess(log.index(treino), log.index("Status da Certificação PCS:"))

    def test_aprovacao_direta(self):
        resultado = self.executar()
        self.verificar_entrega(resultado)
        self.assertIn("80454 linhas de treino e 26818 de validação", resultado.stdout)
        self.assertNotIn("Ativando Plano B", resultado.stdout)

    def test_recuperacao_pelo_plano_b(self):
        resultado = self.executar("--tamanho-amostra", "1000", "--simular-falhas")
        self.verificar_entrega(resultado)
        self.assertIn("750 linhas de treino e 250 de validação", resultado.stdout)
        self.assertEqual(resultado.stdout.count("Ativando Plano B"), 1)
        self.assertIn("diagnostico_preparo(extremo_residual)", resultado.stdout)
        self.assertIn("S_limpeza=", resultado.stdout)
        self.assertLess(resultado.stdout.index("Ativando Plano B"), resultado.stdout.index("Iniciando treinamento"))

    def test_reprovacao_das_duas_tentativas(self):
        with TemporaryDirectory() as temp:
            pasta = Path(temp)
            resultado = self.executar("--tamanho-amostra", "1000", "--limiar-estabilidade", "1",
                                      "--avaliacao-externa", "--saida-externa", temp,
                                      "--teste-externo", str(pasta / "teste_inexistente.csv"),
                                      "--rotulos-externos", str(pasta / "inexistentes.csv"))
            arquivo, = pasta.glob("*/relatorio.json")
            relatorio = json.loads(arquivo.read_text(encoding="utf8"))
            self.assertFalse(arquivo.with_name("predicoes.csv").exists())
        primeira, segunda = relatorio["historico_preparo"]
        self.assertEqual(primeira["diagnostico_emitido"]["codigo"], "estabilidade_amostragem_baixa")
        self.assertEqual(primeira["diagnostico_emitido"], segunda["diagnostico_origem"])
        self.assertEqual(segunda["plano"], "plano_reduzir_variavel_instavel")
        self.assertEqual(segunda["motivo_encerramento"], "limite de tentativas atingido")
        self.assertFalse(any(t["modelagem_autorizada"] for t in relatorio["historico_preparo"]))
        self.assertEqual(relatorio["historico_modelagem"], [])
        self.assertEqual(resultado.returncode, 1, resultado.stdout + resultado.stderr)
        self.assertIn("Pré-processamento reprovado", resultado.stderr)
        self.assertEqual(resultado.stdout.count("REJEITADO."), 2)
        self.assertNotIn("Iniciando treinamento", resultado.stdout)
        self.assertNotIn("Status da Certificação PCS:", resultado.stdout)
        self.assertNotIn("Lendo rótulos", resultado.stdout)

    def test_uma_variavel_reprova_sem_autocorrelacao(self):
        with TemporaryDirectory() as temp:
            csv = Path(temp) / "treino.csv"
            csv.write_text("x,y\n" + "\n".join(f"{i},{i % 2}" for i in range(40)), encoding="utf8")
            resultado = self.executar("--dataset", str(csv), "--alvo", "y", "--limiar-estabilidade", "0")
        self.assertEqual(resultado.returncode, 1, resultado.stdout + resultado.stderr)
        self.assertIn("S_dados=None (sem_estatisticas_comparaveis)", resultado.stdout)
        self.assertIn("sem plano aplicável", resultado.stderr)
        self.assertNotIn("Autorização para modelagem concedida", resultado.stdout)

    def test_ablacao_preserva_auditoria_e_encerra_na_primeira_reprovacao(self):
        casos = (
            ("--simular-falhas", "Pré-processamento reprovado", "Ativando Plano B"),
            ("--limiar-estabilidade-modelo", "Modelagem reprovada", "Troca de plano:"),
        )
        for opcao, erro, troca in casos:
            with self.subTest(opcao=opcao), TemporaryDirectory() as temp:
                args = (opcao,) if opcao == "--simular-falhas" else (opcao, "1")
                resultado = self.executar("--tamanho-amostra", "1000", *args, "--sem-replanejamento",
                                          "--avaliacao-externa", "--saida-externa", temp)
                self.assertEqual(resultado.returncode, 1, resultado.stdout + resultado.stderr)
                self.assertIn(erro, resultado.stderr)
                self.assertNotIn(troca, resultado.stdout)
                arquivo, = Path(temp).glob("*/relatorio.json")
                relatorio = json.loads(arquivo.read_text(encoding="utf8"))
                self.assertEqual(len(relatorio["historico_preparo"]), 1)
                self.assertEqual(len(relatorio["historico_modelagem"]), int(opcao != "--simular-falhas"))
                self.assertIsNone(relatorio["metricas_externas"])

    def test_datasets_personalizados(self):
        casos = [
            (["--dataset", "data/online_shopping/train.csv", "--alvo", "Revenue"], "F1="),
            (["--dataset", "data/obesity_risks/train.csv", "--alvo", "NObeyesdad"], "F1="),
            (
                ["--dataset", "data/ames_houses/train.csv", "--alvo", "SalePrice",
                 "--tarefa", "regressao", "--ignorar", "Order"],
                "R²=",
            ),
        ]
        for args, metrica in casos:
            with self.subTest(dataset=args[1]):
                resultado = self.executar(*args)
                self.verificar_entrega(resultado)
                self.assertIn(metrica, resultado.stdout)

    def test_compara_ames_com_e_sem_json_ao_lado_do_treino(self):
        opcoes = ("--dataset", "data/ames_houses/train.csv", "--alvo", "SalePrice",
                  "--tarefa", "regressao", "--id-coluna", "Order", "--avaliacao-externa")
        with TemporaryDirectory() as temp:
            relatorios = []
            for modo, acao in (("--metadados", "Missing"), ("--sem-metadados", "moda")):
                with self.subTest(modo=modo):
                    pasta = Path(temp) / modo.removeprefix("--")
                    resultado = self.executar(*opcoes, modo, "--saida-externa", str(pasta))
                    self.verificar_entrega(resultado)
                    self.assertRegex(resultado.stdout, rf"Alley \| [^\r\n]+\| {acao}:")
                    arquivo, = pasta.glob("*/relatorio.json")
                    relatorios.append(json.loads(arquivo.read_text(encoding="utf8")))
            com, sem = relatorios
            self.assertEqual(Path(com["metadados"]["arquivo"]), Path("data/ames_houses/metadados.json"))
            self.assertEqual(com["metadados"]["colunas"]["Alley"]["ausencia"], "informativa")
            historia_ames = com["historico_preparo"][0]["estabilidade"]
            self.assertIn("moda_em_ausencias_informativas", historia_ames["contrastes"])
            self.assertEqual(historia_ames["limpeza"]["status"], "medido")
            self.assertNotIn("moda_em_ausencias_informativas",
                             sem["historico_preparo"][0]["estabilidade"]["contrastes"])
            self.assertIsNone(sem["metadados"])
            self.assertEqual(com["linhas_teste_externo"], sem["linhas_teste_externo"])

    def test_alvo_ausente_no_csv(self):
        resultado = self.executar("--dataset", "data/online_shopping/train.csv", "--alvo", "Inexistente")
        self.assertEqual(resultado.returncode, 1)
        self.assertIn("Coluna alvo 'Inexistente' ausente no CSV", resultado.stderr)
        self.assertNotIn("Agent:ExploreAgent", resultado.stdout)

    def test_esgota_planos_sem_abrir_rotulos_externos(self):
        with TemporaryDirectory() as temp:
            pasta = Path(temp)
            resultado = self.executar("--tamanho-amostra", "1000", "--limiar-estabilidade-modelo", "1",
                                      "--avaliacao-externa", "--saida-externa", temp,
                                      "--rotulos-externos", str(pasta / "rotulos_inexistentes.csv"))
            self.assertEqual(resultado.returncode, 1, resultado.stdout + resultado.stderr)
            self.assertIn("Modelagem reprovada", resultado.stderr)
            self.assertEqual(resultado.stdout.count("Troca de plano:"), 2)
            self.assertIn("Troca de plano: todas_as_variaveis -> modelos_regularizados", resultado.stdout)
            self.assertIn("Troca de plano: modelos_regularizados -> selecao_de_variaveis", resultado.stdout)
            self.assertEqual(resultado.stdout.count("Iniciando treinamento de hipóteses"), 3)
            self.assertNotIn("Reajuste final", resultado.stdout)
            self.assertNotIn("Lendo rótulos", resultado.stdout)
            ensaio, = pasta.iterdir()
            self.assertFalse((ensaio / "predicoes.csv").exists())
            relatorio = json.loads((ensaio / "relatorio.json").read_text(encoding="utf8"))
            self.assertIsNone(relatorio["modelo"])
            self.assertIsNone(relatorio["metricas_externas"])
            self.assertEqual(relatorio["linhas_reajuste"], 0)
            self.assertEqual([t["plano"] for t in relatorio["historico_modelagem"]],
                             ["todas_as_variaveis", "modelos_regularizados", "selecao_de_variaveis"])

    def test_rejeita_roc_auc_incompativel_antes_do_treino(self):
        casos = [
            (["--tarefa", "regressao"], "incompatível com regressao"),
            (["--dataset", "data/obesity_risks/train.csv", "--alvo", "NObeyesdad"], "classificação binária"),
        ]
        for args, mensagem in casos:
            with self.subTest(args=args):
                resultado = self.executar("--metrica", "roc_auc", *args)
                self.assertNotEqual(resultado.returncode, 0)
                self.assertIn(mensagem, resultado.stderr)
                self.assertNotIn("Iniciando treinamento", resultado.stdout)
