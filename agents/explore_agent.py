"""Agente BDI responsável pela exploração, limpeza e preparação dos dados."""
from functools import partial
from typing import Any, Optional
from maspy import Agent, Belief, Goal, achieve, gain, pl, tell, Any as MaspyAny
from tools.exploration import associacao_com_alvo, correlacoes_extremas, perfil_coluna
from tools.preprocessing import criar_preprocessador, criar_preprocessador_por_perfil


PREPARO_PADRAO = ("plano_a_padrao", partial(criar_preprocessador, robusto=False))
PREPARO_CONTINGENCIA = ("plano_b_contingencia_knn_iqr", partial(criar_preprocessador, robusto=True))


class ExploreAgent(Agent):
    """Agente BDI que executa limpeza padrão (Plano A) ou contingência (Plano B)."""

    PREPARO_PADRAO = PREPARO_PADRAO
    PREPARO_CONTINGENCIA = PREPARO_CONTINGENCIA

    LIMIAR_AUSENCIA_MEDIANA = 0.15
    LIMIAR_EXTREMOS_MEDIANA = 0.05
    LIMIAR_UNICIDADE_ID = 0.98
    LIMIAR_OCUPACAO_ID = 0.50
    LIMIAR_PROXY = 0.98
    LIMIAR_COLINEARIDADE = 0.98
    PARES_MINIMOS_COLINEARIDADE = 30
    COBERTURA_COLINEARIDADE = 0.80

    def __init__(self, name: Optional[str] = "ExploreAgent"):
        super().__init__(
            name=name,
            beliefs=[
                Belief("tentativa_atual", 1),
                Belief("dataset_pre_processado", "pendente"),
            ],
            goals=[
                Goal("dados_pre_processados_adequadamente"),
            ],
        )

    @classmethod
    def decidir_preparo(cls, features, alvo, tarefa, metadados):
        decisoes = {}
        numericas = {}
        for coluna, valores in features.items():
            regra = metadados.get(coluna, {})
            perfil, observados = perfil_coluna(valores, regra)
            tipo = perfil["tipo"]
            if tipo == "data":
                acao, motivo = "calendario", f"data declarada ({regra['formato']}); mediana dos atributos"
            elif regra.get("ausencia") == "informativa":
                acao, motivo = "Missing", "ausência declarada informativa"
            elif tipo == "categorica":
                acao, motivo = "moda", "ausência tratada como desconhecida; codificação one-hot"
            else:
                sem_valor = perfil["proporcao_sem_valor"]
                acao, motivo = "media", "limiares de imputação por mediana não atingidos"
                if sem_valor == 0:
                    motivo = "sem valores a imputar no treino; média disponível para transformação"
                elif sem_valor >= cls.LIMIAR_AUSENCIA_MEDIANA:
                    acao, motivo = "mediana", f"sem valor >= {cls.LIMIAR_AUSENCIA_MEDIANA:.0%}"
                elif perfil["iqr"] == 0:
                    motivo = f"IQR zero e sem valor < {cls.LIMIAR_AUSENCIA_MEDIANA:.0%}"
                elif perfil["proporcao_extremos_iqr"] >= cls.LIMIAR_EXTREMOS_MEDIANA:
                    acao, motivo = "mediana", f"IQR positivo e extremos >= {cls.LIMIAR_EXTREMOS_MEDIANA:.0%}"

            niveis = perfil["cardinalidade"] + (acao == "Missing" and perfil["ausentes"] > 0
                                                and "Missing" not in set(observados.dropna()))
            alertas = []
            if (perfil["observados"] >= 10 and perfil["proporcao_sem_valor"] <= 0.05
                    and perfil["unicidade"] >= cls.LIMIAR_UNICIDADE_ID):
                ocupacao = perfil.get("ocupacao_intervalo")
                if ocupacao is not None and ocupacao >= cls.LIMIAR_OCUPACAO_ID:
                    alertas.append(f"possível ID (unicidade {perfil['unicidade']:.2%} >= {cls.LIMIAR_UNICIDADE_ID:.0%}; "
                                   f"ocupação do intervalo inteiro {ocupacao:.2%} >= {cls.LIMIAR_OCUPACAO_ID:.0%})")
                elif tipo == "categorica":
                    alertas.append(f"possível ID (unicidade textual {perfil['unicidade']:.2%} >= {cls.LIMIAR_UNICIDADE_ID:.0%})")
            associacao = associacao_com_alvo(observados, alvo, tarefa)
            if associacao is not None and associacao[1] >= cls.LIMIAR_PROXY:
                metodo, valor, n = associacao
                alertas.append(f"possível proxy ({metodo}={valor:.4f} >= {cls.LIMIAR_PROXY:.2f}; n={n})")
            decisoes[coluna] = {
                "perfil": perfil, "acao": acao if niveis > 1 else "excluir",
                "motivo": motivo if niveis > 1 else "sem variação útil no treino",
                "alternativa": acao, "alertas": alertas,
            }

            if tipo == "numerica" and niveis > 1:
                numericas[coluna] = observados

        for primeira, segunda, r, n in correlacoes_extremas(
            numericas, limiar=cls.LIMIAR_COLINEARIDADE, minimo_pares=cls.PARES_MINIMOS_COLINEARIDADE,
            cobertura=cls.COBERTURA_COLINEARIDADE,
        ):
            decisoes[primeira]["alertas"].append(
                f"colinearidade extrema com '{segunda}' (Pearson r={r:.4f}; "
                f"|r| >= {cls.LIMIAR_COLINEARIDADE:.2f}; n={n}/{len(features)} pares completos; "
                f"mínimo de {cls.PARES_MINIMOS_COLINEARIDADE} pares e {cls.COBERTURA_COLINEARIDADE:.0%} de cobertura). "
                "Ambas as colunas foram mantidas"
            )

        if all(d["acao"] == "excluir" for d in decisoes.values()):
            reserva = max(decisoes.values(), key=lambda d: d["perfil"]["observados"])
            reserva.update(acao=reserva["alternativa"], motivo="preserva uma entrada quando todas são constantes ou vazias")
        return decisoes

    def registrar_perfil(self, decisoes, n_linhas, ignoradas):
        self.print(f"Perfil do treino interno: {n_linhas} linhas, {len(decisoes)} colunas de entrada.")
        if ignoradas:
            self.print(f"Exclusões declaradas ou padrão da CLI: {', '.join(ignoradas)}.")
        for coluna, decisao in decisoes.items():
            perfil = decisao["perfil"]
            detalhes = (f"{perfil['tipo_csv']}→{perfil['tipo']}, ausentes={perfil['ausentes']} "
                        f"({perfil['proporcao_ausentes']:.2%}), inválidos={perfil['invalidos']}, "
                        f"cardinalidade={perfil['cardinalidade']}, constante={perfil['constante']}")
            if "quantis" in perfil:
                q1, mediana, q3 = perfil["quantis"].values()
                detalhes += (f", q1/mediana/q3={q1:.4g}/{mediana:.4g}/{q3:.4g}, "
                             f"mín/máx={perfil['minimo']:.4g}/{perfil['maximo']:.4g}, "
                             f"extremos IQR={perfil['extremos_iqr']} ({perfil['proporcao_extremos_iqr']:.2%})")
            self.print(f"{coluna} | {detalhes} | {decisao['acao']}: {decisao['motivo']}.")
            for alerta in decisao["alertas"]:
                self.print(f"Alerta em {coluna}: {alerta}. Preparo aplicado à coluna: {decisao['acao']}.")

    def construir_preparo(self, plano, padrao, *, robusto=False):
        if plano != padrao:
            return plano[1]
        return partial(criar_preprocessador_por_perfil, acoes=self.acoes_preparo,
                       metadados=self.metadados_preparo, robusto=robusto)

    @pl(gain, Goal("dados_pre_processados_adequadamente"))
    def plano_limpeza_padrao(self, src: str) -> None:
        info_nulidades = self.verificar_nulidades()
        self.add(Belief("nulidade_variaveis", 1 if info_nulidades["has_nulls"] else 0))

        features, alvo, tarefa, metadados, ignoradas = self.obter_dados_exploracao()
        decisoes = self.decidir_preparo(features, alvo, tarefa, metadados)
        self.acoes_preparo = {coluna: decisao["acao"] for coluna, decisao in decisoes.items()}
        self.metadados_preparo = metadados
        self.registrar_perfil(decisoes, len(features), ignoradas)

        estrategia, _ = self.PREPARO_PADRAO
        construir = self.construir_preparo(self.PREPARO_PADRAO, PREPARO_PADRAO)
        self.print(f"Executando Plano A ({estrategia})...")
        res = self.aplicar_preparo(estrategia=estrategia, construir=construir)

        self.rm(Belief("dataset_pre_processado", MaspyAny))
        self.add(Belief("dataset_pre_processado", res))

        self.print("Plano A finalizado. Solicitando auditoria PCS...")
        self.send("PCSAgent", achieve, Goal("auditar_dados_pre_processados", res))

    @pl(gain, Goal("adotar_plano_alternativo", MaspyAny))
    def plano_contingencia(self, src: str, feedback: Any) -> None:
        self.print(f"Rejeição recebida de {src}. Feedback: {feedback}")
        estrategia, _ = self.PREPARO_CONTINGENCIA
        construir = self.construir_preparo(self.PREPARO_CONTINGENCIA, PREPARO_CONTINGENCIA, robusto=True)
        self.print(f"Ativando Plano B ({estrategia})...")
        if self.PREPARO_CONTINGENCIA == PREPARO_CONTINGENCIA:
            numericas = [col for col, acao in self.acoes_preparo.items() if acao in ("media", "mediana")]
            self.print(f"Contingência após rejeição do PCS: KNN e limites IQR nas numéricas {numericas}.")

        # Atualiza a crença de tentativa para o ciclo de contingência
        self.rm(Belief("tentativa_atual", MaspyAny))
        self.add(Belief("tentativa_atual", 2))

        res = self.aplicar_preparo(estrategia=estrategia, construir=construir)

        self.rm(Belief("dataset_pre_processado", MaspyAny))
        self.add(Belief("dataset_pre_processado", res))

        self.print("Plano B finalizado. Reenviando dados pré-processados para auditoria PCS...")
        self.send("PCSAgent", achieve, Goal("auditar_dados_pre_processados", res))

    @pl(gain, Belief("pre_processamento_reprovado", MaspyAny))
    def encerrar_por_reprovacao(self, src: str, motivo: str) -> None:
        self.stop_cycle()

    @pl(gain, Belief("estabilidade_pcs_aprovada", MaspyAny))
    def plano_liberacao_features(self, src: str, status: Any) -> None:
        self.print("Estabilidade PCS aprovada. Executando plano de liberação...")
        features_info = self.obter_matriz_features_aprovadas()

        self.print(f"Enviando matriz_features_aprovadas ao ModelAgent ({features_info['n_features']} variáveis).")
        self.send("ModelAgent", tell, Belief("matriz_features_aprovadas", features_info))
        self.stop_cycle()
