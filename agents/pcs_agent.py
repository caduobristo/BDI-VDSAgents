"""Agente BDI responsável pela auditoria e certificação dos princípios PCS."""
from statistics import mean
from time import perf_counter
from typing import Any, Literal, Optional, TypedDict
from maspy import Agent, Belief, Goal, achieve, gain, pl, tell, Any as MaspyAny
from tools.modeling import NOMES_METRICAS


LIMIAR_PREPARO = 0.95


class AlvoDiagnostico(TypedDict):
    tipo: Literal["dataset", "coluna", "candidato"]
    nome: str | None


class DiagnosticoPCS(TypedDict):
    etapa: Literal["preparo", "modelagem"]
    codigo: str
    evidencia: dict[str, Any]
    limiar: float | int | None
    alvo: AlvoDiagnostico


class PCSAgent(Agent):
    """Agente supervisor que audita estabilidade de dados e predições sob os princípios PCS."""

    LIMIARES_PREVISIBILIDADE = {"accuracy": 0.70, "roc_auc": 0.50, "r2": 0.0}
    TEMPO_MAXIMO_MODELO = 30.0
    MAX_TENTATIVAS_PREPARO = 2

    def __init__(self, name: Optional[str] = "PCSAgent", limiar_estabilidade: float = LIMIAR_PREPARO,
                 limiar_estabilidade_modelo: float = 0.80, limite_tempo_modelo: float = TEMPO_MAXIMO_MODELO,
                 replanejamento: bool = True):
        super().__init__(
            name=name,
            beliefs=[
                Belief("limiar_estabilidade", limiar_estabilidade),
                Belief("limiar_estabilidade_modelo", limiar_estabilidade_modelo),
                Belief("limite_tempo_modelo", limite_tempo_modelo),
            ],
        )
        self.replanejamento = replanejamento
        self.historico_preparo = []
        self.historico_modelagem = []
        self.modelagem_autorizada = False

    def diagnosticar_preparo(self, data_meta, estabilidade, limiar):
        diagnosticos: list[DiagnosticoPCS] = []

        def registrar(codigo, evidencia, corte, coluna=None):
            diagnosticos.append({
                "etapa": "preparo", "codigo": codigo, "evidencia": evidencia, "limiar": corte,
                "alvo": {"tipo": "coluna" if coluna is not None else "dataset", "nome": coluna},
            })

        if estabilidade is None:
            for coluna, quantidade in data_meta["ausentes"].items():
                registrar("valores_ausentes", {"quantidade": quantidade}, 0, coluna)
            outros_testes = set(data_meta["testes_falhos"]) - {"Missing Values Test"}
            if outros_testes or not diagnosticos:
                registrar("integridade_preparo", {"relatorio": data_meta["report"]}, 0)
            return diagnosticos

        extremo = self.medir_extremo_simulado()
        if extremo:
            corte = extremo["p99"] + 3 * extremo["iqr"]
            if extremo["maximo"] > corte:
                registrar("extremo_residual", extremo, corte, extremo["coluna"])
        if estabilidade["falhas_de_ajuste"]:
            registrar("falha_ajuste_perturbado", {"falhas": estabilidade["falhas_de_ajuste"]}, 0)

        variaveis = self.obter_variaveis_com_variacao()
        imputadas = {coluna for mudancas in estabilidade["contrastes"].values() for coluna in mudancas}
        for chave, dimensao in (("limpeza", "limpeza"), ("dados", "amostragem")):
            medicao = estabilidade[chave]
            if medicao["status"] == "sem_estatisticas_comparaveis":
                registrar("sem_estatisticas_comparaveis", {"dimensao": dimensao,
                          "pares_finitos": medicao["pares_finitos"], "comparacoes": medicao["comparacoes"]},
                          estabilidade["min_pares_finitos_por_comparacao"])
            elif medicao["escore"] is not None and medicao["escore"] < limiar:
                desvios = medicao["desvios_por_coluna"]
                elegiveis = [c for c in variaveis if c in desvios and (chave == "dados" or c in imputadas)]
                coluna = max(elegiveis, key=desvios.get, default=None)
                registrar(f"estabilidade_{dimensao}_baixa", {"escore": medicao["escore"],
                          "diferenca_media_coluna": desvios.get(coluna), "pares_finitos": medicao["pares_finitos"],
                          "variaveis_com_variacao": len(variaveis)}, limiar, coluna)
        return diagnosticos

    def escolher_diagnostico_preparo(self, data_meta, diagnosticos):
        if not self.replanejamento or data_meta["attempt"] >= self.MAX_TENTATIVAS_PREPARO:
            return None
        if any(d["codigo"] in ("integridade_preparo", "falha_ajuste_perturbado", "sem_estatisticas_comparaveis")
               for d in diagnosticos):
            return None
        for diagnostico in diagnosticos:
            codigo, coluna = diagnostico["codigo"], diagnostico["alvo"]["nome"]
            if codigo in ("extremo_residual", "valores_ausentes") and coluna in data_meta["numericas_com_imputacao"]:
                return diagnostico
            if (codigo in ("estabilidade_limpeza_baixa", "estabilidade_amostragem_baixa") and coluna is not None
                    and data_meta["permite_reducao"] and diagnostico["evidencia"]["variaveis_com_variacao"] >= 3):
                return diagnostico
        return None

    @pl(gain, Goal("auditar_dados_pre_processados", MaspyAny))
    def plano_auditar_pre_processamento(self, src: str, data_meta: Any) -> None:
        inicio = perf_counter()
        self.print(f"Iniciando auditoria PCS sobre dados pré-processados recebidos de {src}...")
        limiar = self.get(Belief("limiar_estabilidade", MaspyAny), ck_src=False).values
        estabilidade = self.medir_estabilidade_preparo() if data_meta["tests_passed"] else None
        diagnosticos = self.diagnosticar_preparo(data_meta, estabilidade, limiar)
        replanejar = self.escolher_diagnostico_preparo(data_meta, diagnosticos)
        mensagem = "adotar_plano_alternativo" if replanejar else "pre_processamento_reprovado"
        if not diagnosticos:
            mensagem = "estabilidade_pcs_aprovada"
            self.gerar_perturbacoes_bootstrap()
            self.modelagem_autorizada = True
        if estabilidade is not None:
            dados, limpeza = estabilidade["dados"], estabilidade["limpeza"]
            aplicaveis = [m for m in (dados, limpeza) if m["status"] != "nao_aplicavel"]
            estabilidade["escore_preparo"] = (min(m["escore"] for m in aplicaveis)
                                             if all(m["escore"] is not None for m in aplicaveis) else None)
            self.print(f"S_dados={dados['escore']} ({dados['status']}) | "
                       f"S_limpeza={limpeza['escore']} ({limpeza['status']}) | limiares={limiar:g}/{limiar:g} | "
                       f"{estabilidade['equacao']} | sementes={estabilidade['sementes']} | "
                       f"{estabilidade['ajustes']} ajustes em {estabilidade['tempo_segundos']:.3f}s.")
        desfecho = "replanejar" if replanejar else "reprovado" if diagnosticos else "aprovado"
        self.historico_preparo.append({
            "tentativa": data_meta["attempt"], "plano": data_meta["strategy"],
            "integridade": {"aprovada": data_meta["tests_passed"], "relatorio": data_meta["report"]},
            "estabilidade": estabilidade, "limiares": {"dados": limiar, "limpeza": limiar},
            "diagnosticos": diagnosticos, "diagnostico_emitido": replanejar,
            "diagnostico_origem": data_meta["diagnostico_origem"], "crenca": data_meta["crenca"],
            "mudancas": data_meta.get("mudancas", {}),
            "desfecho": desfecho, "mensagem": mensagem, "modelagem_autorizada": self.modelagem_autorizada,
            "tempo_preparo_segundos": data_meta["tempo_preparo_segundos"],
            "tempo_auditoria_segundos": perf_counter() - inicio,
        })
        for diagnostico in diagnosticos:
            codigo, alvo = diagnostico["codigo"], diagnostico["alvo"]
            self.print(f"Diagnóstico de preparo {codigo} | {alvo['tipo']}={alvo['nome']} | "
                       f"evidência={diagnostico['evidencia']} | limiar={diagnostico['limiar']}.")

        if not diagnosticos:
            self.print(f"Para ExploreAgent | APROVADO. {mensagem}.")
            self.print("Para ModelAgent | APROVADO. Autorização para modelagem concedida.")
            self.send("ExploreAgent", tell, Belief("estabilidade_pcs_aprovada", "aprovado"))
            self.send("ModelAgent", achieve, Goal("autorizacao_para_modelagem", "concedida"))
            return
        self.print(f"Para ExploreAgent | REJEITADO. {mensagem}.")
        if replanejar:
            self.send("ExploreAgent", achieve, Goal("adotar_plano_alternativo", replanejar))
            return
        motivo = "replanejamento desativado" if not self.replanejamento else (
            "limite de tentativas atingido" if data_meta["attempt"] >= self.MAX_TENTATIVAS_PREPARO
            else "sem plano aplicável aos diagnósticos")
        self.historico_preparo[-1]["motivo_encerramento"] = motivo
        details = f"{', '.join(d['codigo'] for d in diagnosticos)} ({motivo})."
        for destino in ("ExploreAgent", "ModelAgent"):
            self.send(destino, tell, Belief("pre_processamento_reprovado", details))
        self.stop_cycle()

    @pl(gain, Belief("modelagem_falhou", MaspyAny))
    def encerrar_por_falha_na_modelagem(self, src: str, motivo: str) -> None:
        self.print(f"Modelagem interrompida por {src}: {motivo}")
        self.stop_cycle()

    @staticmethod
    def causa_principal(auditorias, planos_disponiveis=None):
        """Prioriza as causas observadas, considerando os planos disponíveis quando informados."""
        causas = {causa for auditoria in auditorias.values() for causa in auditoria["causas"]}
        for causa in ("computabilidade", "estabilidade", "previsibilidade"):
            if causa in causas and (planos_disponiveis is None or planos_disponiveis.get(causa, False)):
                return causa
        return None

    def auditar_predicoes_pcs(self, predictions_data, limiar_estabilidade, limite_tempo=TEMPO_MAXIMO_MODELO):
        """Aprova ou reprova cada candidato. A escolha entre os aprovados é do ModelAgent."""
        modelos = predictions_data["models"]
        criterio = predictions_data["primary_metric"]
        limiar_previsibilidade = self.LIMIARES_PREVISIBILIDADE[criterio]
        auditorias = {}
        for nome, dados in modelos.items():
            valor = dados["metricas"][criterio]
            estabilidade = dados["perturbation_stability"]
            tempo = dados["tempo_treino_segundos"]
            verificacoes = (
                ("previsibilidade", valor > limiar_previsibilidade, {criterio: valor}, limiar_previsibilidade,
                 f"{criterio}={valor:.4f} precisa superar {limiar_previsibilidade:.2f}"),
                ("estabilidade", estabilidade >= limiar_estabilidade, {"estabilidade": estabilidade},
                 limiar_estabilidade, f"estabilidade abaixo do limiar {limiar_estabilidade:g}"),
                ("computabilidade", tempo < limite_tempo, {"tempo_treino_segundos": tempo}, limite_tempo,
                 f"treino levou {tempo:.3f} s, limite de {limite_tempo:g} s"),
            )
            motivos, diagnosticos = [], []
            for causa, passou, evidencia, limiar, motivo in verificacoes:
                if not passou:
                    motivos.append(motivo)
                    diagnosticos.append(DiagnosticoPCS(
                        etapa="modelagem", codigo=causa, evidencia=evidencia, limiar=limiar,
                        alvo={"tipo": "candidato", "nome": nome},
                    ))
            auditorias[nome] = {
                "metricas": dados["metricas"], "estabilidade": estabilidade, "tempo_treino_segundos": tempo,
                "aprovado": not motivos, "motivos": motivos, "causas": [d["codigo"] for d in diagnosticos],
                "diagnosticos": diagnosticos,
            }

        aprovados = [nome for nome, auditoria in auditorias.items() if auditoria["aprovado"]]
        mean_stability = mean(m["perturbation_stability"] for m in modelos.values())
        concordancia = predictions_data["inter_model_agreement"]
        return {
            "status": "CERTIFICADO" if aprovados else "REPROVADO",
            "aprovados": aprovados,
            "best_hypothesis": None,
            "auditoria": {
                "plano": predictions_data["plano"], "variaveis": predictions_data["variaveis"],
                "criterio": criterio, "limiar_previsibilidade": limiar_previsibilidade,
                "limiar_estabilidade": limiar_estabilidade, "limite_tempo_modelo": limite_tempo,
                "modelos": auditorias, "aprovados": aprovados,
                "tempo_segundos": predictions_data["elapsed_time_seconds"],
                "modelo_selecionado": None,
            },
            "primary_metric": criterio,
            "validation_scores": {nome: dados["metricas"][criterio] for nome, dados in modelos.items()},
            "computability": {
                "execution_time_seconds": round(predictions_data["elapsed_time_seconds"], 3),
                "limite_por_modelo_segundos": limite_tempo,
            },
            "stability": {
                "mean_perturbation_stability": round(mean_stability, 4),
                "inter_model_agreement": round(concordancia, 4) if concordancia is not None else None,
            },
        }

    @pl(gain, Goal("auditar_predicoes_modelos", MaspyAny))
    def plano_auditar_predicoes_modelos(self, src: str, predictions_data: Any) -> None:
        self.print(f"Auditando desempenho e estabilidade preditiva dos candidatos recebidos de {src}...")

        limiar = self.get(Belief("limiar_estabilidade_modelo", MaspyAny), ck_src=False).values
        limite = self.get(Belief("limite_tempo_modelo", MaspyAny), ck_src=False).values
        certificate = self.auditar_predicoes_pcs(predictions_data, limiar_estabilidade=limiar, limite_tempo=limite)
        tentativa = certificate["auditoria"]
        criterio = tentativa["criterio"]
        for nome, resultado in tentativa["modelos"].items():
            decisao = "APROVADO" if resultado["aprovado"] else "REPROVADO"
            motivo = " | ".join(resultado["motivos"])
            self.print(f"{nome} {decisao} | {NOMES_METRICAS[criterio]}={resultado['metricas'][criterio]:.4f} "
                       f"| estabilidade={resultado['estabilidade']:.4f} "
                       f"| treino={resultado['tempo_treino_segundos']:.3f}s" + (f" | {motivo}" if motivo else ""))

        sem_modelo = not certificate["aprovados"]
        causa = None
        replanejar = False
        if sem_modelo:
            if self.replanejamento:
                causa = self.causa_principal(tentativa["modelos"], predictions_data["planos_disponiveis"])
                replanejar = causa is not None
            if not replanejar:
                causa = self.causa_principal(tentativa["modelos"])
        tentativa["causa"] = causa
        tentativa["tentativa"] = len(self.historico_modelagem) + 1
        tentativa["crenca"] = "nenhum_modelo_aprovado" if sem_modelo else "modelo_aprovado"
        tentativa["mensagem"] = "replanejar_modelagem" if replanejar else "certificacao_pcs_emitida"
        self.historico_modelagem.append(tentativa)
        if replanejar:
            self.print("Para ModelAgent | Nenhum candidato aprovado. Solicitando replanejamento.")
            self.send("ModelAgent", achieve, Goal("replanejar_modelagem", tentativa))
            return

        certificate["historico_modelagem"] = self.historico_modelagem.copy()
        self.print(f"Certificação final: {certificate['status']}. Aprovados: {', '.join(certificate['aprovados']) or 'nenhum'}.")
        self.send("ModelAgent", tell, Belief("certificacao_pcs_emitida", certificate))
        self.stop_cycle()
