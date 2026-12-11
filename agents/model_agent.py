"""Agente BDI responsável pela construção, inferência e validação de modelos concorrentes."""
from typing import Any, Optional
from maspy import Agent, Belief, Goal, achieve, gain, pl, tell, Any as MaspyAny
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tools.modeling import formatar_metricas


class _PredicaoSequencial:
    """Treina as árvores em paralelo e prevê em sequência.

    Na predição paralela a ordem da soma entre árvores varia e muda as últimas casas
    decimais, em sequência o resultado é reproduzível.
    """

    def _sequencial(self, metodo, X):
        n_jobs, self.n_jobs = self.n_jobs, None
        try:
            return getattr(super(), metodo)(X)
        finally:
            self.n_jobs = n_jobs

    def predict(self, X):
        return self._sequencial("predict", X)


class FlorestaClassificacao(_PredicaoSequencial, RandomForestClassifier):
    def predict_proba(self, X):
        return self._sequencial("predict_proba", X)


class FlorestaRegressao(_PredicaoSequencial, RandomForestRegressor):
    pass


PLANO_COMPLETO = "todas_as_variaveis"
PLANO_REGULARIZADO = "modelos_regularizados"
PLANO_REDUZIDO = "selecao_de_variaveis"


class ModelAgent(Agent):
    """Agente BDI que treina hipóteses concorrentes e consolida predições após validação PCS.

    O estado da modelagem fica nas crenças. 
    A meta treinar_modelo tem três
    planos alternativos, e o MASPY escolhe o primeiro cujo contexto é verdadeiro:

    - plano_completo: primeira tentativa, com todas as variáveis.
    - plano_regularizado: o PCS reprovou por estabilidade.
    - plano_reduzido: o PCS reprovou por outro motivo ou o plano regularizado
      já foi usado; mantém metade das variáveis.
    """

    def __init__(self, name: Optional[str] = "ModelAgent", semente: int = 42):
        # As duas mensagens de liberação podem chegar no mesmo ciclo.
        super().__init__(name=name, beliefs=[Belief("semente", semente)], max_intentions=1)
        # Saídas lidas pelo main.py depois que o sistema para.
        self.certificado_final = None
        self.motivo_reprovacao = None
        self.erro_modelagem = None

    # Percepção: cada mensagem vira uma crença e reavalia a meta de treino.

    @pl(gain, Goal("autorizacao_para_modelagem", MaspyAny))
    def ao_receber_autorizacao(self, src: str, payload: Any) -> None:
        self.print(f"Autorização para modelagem recebida de {src}.")
        # adiciona crença de autorização e reavalia a meta de treino.
        self.add(Belief("autorizacao_pcs"))
        self.add(Goal("treinar_modelos"))

    @pl(gain, Belief("matriz_features_aprovadas", MaspyAny))
    def ao_receber_matriz_features(self, src: str, features_info: Any) -> None:
        self.print(f"Matriz de features aprovadas recebida de {src}.")
        # adiciona crença de features recebidas e reavalia a meta de treino.
        self.add(Belief("features_recebidas"))
        self.add(Goal("treinar_modelos"))

    # Planos alternativos para a meta treinar_modelos (a ordem importa).

    @pl(gain, Goal("treinar_modelos"),
        Belief("autorizacao_pcs") & Belief("features_recebidas") & ~Belief("modelagem_iniciada"))
    def plano_completo(self, src: str, *contexto: Any) -> None:
        # verifica se a modelagem foi iniciada.
        # caso não, adiciona crença de modelagem iniciada e inicia a modelagem com todas as variáveis.
        if self.has(Belief("modelagem_iniciada")):
            return
        self.add(Belief("modelagem_iniciada"))
        dados = self.get(Belief("matriz_features_aprovadas", MaspyAny), ck_src=False).values
        if dados["n_features"] > 1:
            self.add(Belief("reducao_possivel"))
        self.print("Condições BDI satisfeitas (autorização PCS e variáveis aprovadas).")
        self.executar_modelagem(PLANO_COMPLETO, self.criar_candidatos)

    @pl(gain, Goal("treinar_modelos"),
        Belief("reprovacao", "estabilidade") & ~Belief("plano_usado", PLANO_REGULARIZADO))
    def plano_regularizado(self, src: str, *contexto: Any) -> None:
        # verifica se o plano regularizado já foi usado. caso não, adiciona crença de plano usado e inicia a modelagem com candidatos regularizados.
        self.executar_modelagem(PLANO_REGULARIZADO, self.criar_candidatos_regularizados)

    @pl(gain, Goal("treinar_modelos"),
        Belief("reprovacao", MaspyAny) & Belief("reducao_possivel")
        & ~Belief("plano_usado", PLANO_REDUZIDO))
    def plano_reduzido(self, src: str, *contexto: Any) -> None:
        # verifica se o plano reduzido já foi usado. caso não, adiciona crença de plano usado e inicia a modelagem com candidatos reduzidos.
        self.executar_modelagem(PLANO_REDUZIDO, self.criar_candidatos, self.selecionar_variaveis)

    @pl(gain, Goal("treinar_modelos"), ~Belief("modelagem_iniciada"))
    def aguardar_liberacao(self, src: str, *contexto: Any) -> None:
        # verifica se a modelagem foi iniciada. caso não, aguarda autorização do PCSAgent ou matriz de features aprovadas.
        faltando = "autorização do PCSAgent" if not self.has(Belief("autorizacao_pcs")) else "matriz de features"
        self.print(f"Aguardando {faltando} para iniciar a modelagem.")

    # Ferramentas de modelagem.

    @staticmethod
    def criar_candidatos(tarefa):
        """Catálogo com um modelo linear, uma floresta e um boosting."""
        if tarefa == "regressao":
            floresta, boosting = FlorestaRegressao, HistGradientBoostingRegressor
            linear = Ridge()
        else:
            floresta, boosting = FlorestaClassificacao, HistGradientBoostingClassifier
            linear = LogisticRegression(max_iter=1000, random_state=42)
        return {
            "RandomForest": floresta(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=42),
            "HistGradientBoosting": boosting(random_state=42),
            type(linear).__name__: make_pipeline(StandardScaler(), linear),
        }

    @staticmethod
    def criar_candidatos_regularizados(tarefa):
        """Mesmo catálogo com menor variância: folhas maiores, árvores menores e mais penalidade."""
        if tarefa == "regressao":
            floresta, boosting = FlorestaRegressao, HistGradientBoostingRegressor
            linear = Ridge(alpha=10.0)
        else:
            floresta, boosting = FlorestaClassificacao, HistGradientBoostingClassifier
            linear = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        return {
            "RandomForest": floresta(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=42),
            "HistGradientBoosting": boosting(max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
                                             random_state=42),
            type(linear).__name__: make_pipeline(StandardScaler(), linear),
        }

    @staticmethod
    def selecionar_variaveis(tarefa, treino, alvo):
        # seleciona metade das variáveis com base na pontuação de f_classif ou f_regression, dependendo da tarefa.
        pontuar = f_regression if tarefa == "regressao" else f_classif
        seletor = SelectKBest(pontuar, k=treino.shape[1] // 2).fit(treino, alvo)
        return list(seletor.get_feature_names_out())

    @staticmethod
    def aplicar_semente(candidatos, semente):
        """Troca o random_state de cada candidato, inclusive dentro de pipelines."""
        for modelo in candidatos.values():
            parametros = [p for p in modelo.get_params() if p == "random_state" or p.endswith("__random_state")]
            modelo.set_params(**{p: semente for p in parametros})
        return candidatos

    def planos_disponiveis(self) -> dict:
        """Indica, por causa de reprovação, se algum plano ainda tem contexto aplicável."""
        regularizado = not self.has(Belief("plano_usado", PLANO_REGULARIZADO))
        reduzido = self.has(Belief("reducao_possivel")) and not self.has(Belief("plano_usado", PLANO_REDUZIDO))
        return {
            "estabilidade": regularizado or reduzido,
            "previsibilidade": reduzido,
            "computabilidade": reduzido,
        }

    def executar_modelagem(self, plano: str, criar, selecionar=None) -> None:
        # verifica se algum plano já foi usado. caso sim, imprime a troca de plano.
        # adiciona crença de plano usado e inicia a modelagem com os candidatos criados pela função criar, e seleciona variáveis se a função selecionar for fornecida.
        # imprime o tempo de execução e as métricas de cada modelo treinado, e envia as predições perturbadas para auditoria final do PCSAgent.
        anterior = self.get(Belief("nenhum_modelo_aprovado", MaspyAny), ck_src=False)
        if anterior:
            self.print(f"Troca de plano: {anterior.values['plano']} -> {plano}.")
        self.add(Belief("plano_usado", plano))
        dados = self.get(Belief("matriz_features_aprovadas", MaspyAny), ck_src=False).values
        self.print(
            f"Treino interno | Iniciando treinamento de hipóteses concorrentes. Plano: {plano}. "
            f"{dados['n_samples']} linhas de treino e {dados['n_validacao']} de validação."
        )

        semente = self.get(Belief("semente", MaspyAny), ck_src=False).values
        try:
            candidatos = self.aplicar_semente(criar(dados["tarefa"]), semente)
            predictions_data = self.treinar_e_avaliar_hipoteses(
                plano=plano, candidatos=candidatos, selecionar=selecionar,
            )
        except Exception as erro:
            # Sem este tratamento, o PCSAgent esperaria a auditoria para sempre.
            self.erro_modelagem = f"plano {plano}: {type(erro).__name__}: {erro}"
            self.print(f"Falha no treino. {self.erro_modelagem}. Encerrando.")
            self.send("PCSAgent", tell, Belief("modelagem_falhou", self.erro_modelagem))
            self.stop_cycle()
            return
        predictions_data["planos_disponiveis"] = self.planos_disponiveis()
        self.print(f"Variáveis da tentativa: {', '.join(predictions_data['variaveis'])}.")

        self.print(f"Treino interno | Treinamento finalizado em {predictions_data['elapsed_time_seconds']:.3f}s.")
        for nome, resultado in predictions_data["models"].items():
            metricas = formatar_metricas(resultado["metricas"])
            self.print(f"{nome}: {metricas}, estabilidade={resultado['perturbation_stability']:.4f}, "
                       f"treino={resultado['tempo_treino_segundos']:.3f}s")
        concordancia = predictions_data["inter_model_agreement"]
        if concordancia is not None:
            self.print(f"Concordância entre hipóteses: {concordancia:.4f}")

        self.print("Submetendo predições perturbadas para auditoria final do PCSAgent...")
        self.send("PCSAgent", achieve, Goal("auditar_predicoes_modelos", predictions_data))

    @pl(gain, Goal("replanejar_modelagem", MaspyAny))
    def replanejar_modelagem(self, src: str, auditoria: Any) -> None:
        causa = auditoria["causa"]
        self.rm(Belief("reprovacao", MaspyAny))
        self.rm(Belief("nenhum_modelo_aprovado", MaspyAny))
        self.add(Belief("nenhum_modelo_aprovado", auditoria))
        self.print(f"Nenhum candidato aprovado. Causa principal: {causa}.")
        # A nova crença reavalia a meta e o MASPY escolhe o plano pelo contexto.
        self.add(Belief("reprovacao", causa))
        self.add(Goal("treinar_modelos"))

    @pl(gain, Belief("pre_processamento_reprovado", MaspyAny))
    def encerrar_por_reprovacao(self, src: str, motivo: str) -> None:
        self.motivo_reprovacao = motivo
        self.stop_cycle()

    # Decisão baseada em utilidade.
    # o PCS aprova, o ModelAgent escolhe.

    @staticmethod
    def utilidade(auditoria, criterio):
        """retorna a utilidade de um modelo aprovado"""
        return (auditoria["metricas"][criterio], auditoria["estabilidade"], -auditoria["tempo_treino_segundos"])

    def escolher_modelo(self, aprovados, criterio):
        # escolhe o modelo aprovado de maior utilidade, ou None se não houver aprovados.
        return max(aprovados, key=lambda nome: self.utilidade(aprovados[nome], criterio), default=None)

    def aplicar_escolha(self, certificate):
        """Escolhe o aprovado de maior utilidade e completa o certificado com ele."""
        tentativa = certificate["auditoria"]
        criterio = certificate["primary_metric"]
        aprovados = {nome: tentativa["modelos"][nome] for nome in certificate["aprovados"]}
        melhor = self.escolher_modelo(aprovados, criterio)
        escolhido = aprovados.get(melhor)
        tentativa["modelo_selecionado"] = melhor
        certificate["historico_modelagem"][-1]["modelo_selecionado"] = melhor
        certificate["best_hypothesis"] = melhor
        certificate["utilidade"] = {nome: list(self.utilidade(dados, criterio)) for nome, dados in aprovados.items()}
        certificate["predictability"] = {**(escolhido["metricas"] if escolhido else {}), "verified": melhor is not None}
        certificate["stability"]["selected_perturbation_stability"] = escolhido["estabilidade"] if escolhido else None
        certificate["stability"]["verified"] = melhor is not None
        certificate["computability"]["selected_training_time_seconds"] = (
            round(escolhido["tempo_treino_segundos"], 3) if escolhido else None
        )
        certificate["computability"]["verified"] = melhor is not None
        return certificate

    @pl(gain, Belief("certificacao_pcs_emitida", MaspyAny))
    def entregar_relatorio_final(self, src: str, certificate: Any) -> None:
        self.print("Relatório analítico consolidado")
        self.print(f"Status da Certificação PCS: {certificate['status']}")
        self.certificado_final = self.aplicar_escolha(certificate)
        if certificate["best_hypothesis"] is None:
            self.print("Planos esgotados. Encerrando sem modelo aprovado.")
            self.stop_cycle()
            return
        if len(certificate["aprovados"]) > 1:
            self.print(f"Escolha por utilidade entre {', '.join(certificate['aprovados'])} "
                       f"(métrica principal, estabilidade, menor tempo).")
        self.print(f"Melhor Hipótese Selecionada: {certificate['best_hypothesis']}")
        metricas = {chave: valor for chave, valor in certificate["predictability"].items() if chave != "verified"}
        self.print(f"P - Previsibilidade: {formatar_metricas(metricas)}")
        computabilidade = certificate["computability"]
        self.print(f"C - Computabilidade: treino do modelo {computabilidade['selected_training_time_seconds']}s "
                   f"(tentativa completa {computabilidade['execution_time_seconds']}s)")
        self.print(f"S - Estabilidade do modelo selecionado: {certificate['stability']['selected_perturbation_stability']:.4f}")
        self.print("Ciclo deliberativo concluído. Entregando resultados.")
        self.stop_cycle()
