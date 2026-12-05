"""Compara moda e Missing na mesma validação interna com um modelo fixo."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from sklearn.base import clone

from agents.explore_agent import ExploreAgent
from agents.model_agent import ModelAgent
from environment.ds_environment import DataScienceEnv
from tools.modeling import METRICAS_SELECAO, avaliar_modelos
from tools.preprocessing import criar_preprocessador_por_perfil


def comparar_imputacoes(env, nome_modelo):
    treino, y_treino, tarefa, metadados, ignoradas = env.obter_dados_exploracao("comparar_preparos")
    decisoes = ExploreAgent.decidir_preparo(treino, y_treino, tarefa, metadados)
    acoes = {coluna: decisao["acao"] for coluna, decisao in decisoes.items()}
    colunas = [coluna for coluna, acao in acoes.items() if acao == "Missing"]
    if not colunas or any(treino[coluna].notna().sum() == 0 for coluna in colunas):
        raise ValueError("A comparação exige colunas categóricas informativas com valores observados no treino.")

    validacao = env.raw_test[treino.columns]
    y_validacao = env.raw_test[env.target_column]
    candidatos = ModelAgent.criar_candidatos(tarefa)
    if nome_modelo not in candidatos:
        raise ValueError(f"Modelo inválido para {tarefa}. Use {', '.join(candidatos)}.")
    candidato = ModelAgent.aplicar_semente({nome_modelo: candidatos[nome_modelo]}, env.semente)

    explicita = criar_preprocessador_por_perfil(treino, acoes, metadados)
    # O mesmo vocabulário mantém a codificação fixa nas duas condições.
    moda = clone(explicita).set_params(Missing__simpleimputer__strategy="most_frequent",
                                      Missing__simpleimputer__fill_value=None)
    rodadas = {}
    for estrategia, preparo in (("moda", moda), ("Missing", explicita)):
        inicio = perf_counter()
        X_treino = preparo.fit_transform(treino, y_treino)
        X_validacao = preparo.transform(validacao)
        tempo_preparo = perf_counter() - inicio
        resultado = avaliar_modelos(tarefa, X_treino, y_treino, X_validacao, y_validacao, (), env.target_column,
                                     candidatos=candidato, metrica_principal=env.metrica_principal)
        modelo = resultado["models"][nome_modelo]
        rodadas[estrategia] = {
            "metricas": modelo["metricas"], "tempo_preparo_segundos": tempo_preparo,
            "tempo_treino_segundos": modelo["tempo_treino_segundos"],
        }

    return {
        "semente": env.semente, "modelo": nome_modelo, "criterio": env.metrica_principal,
        "treino": len(treino), "validacao_interna": len(validacao), "ignoradas": ignoradas,
        "variaveis": list(explicita.get_feature_names_out()), "colunas_comparadas": colunas,
        "ausentes_treino": treino[colunas].isna().sum().to_dict(),
        "ausentes_validacao": validacao[colunas].isna().sum().to_dict(),
        "condicoes": rodadas,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="CSV de treino rotulado.")
    parser.add_argument("--alvo", required=True)
    parser.add_argument("--tarefa", choices=METRICAS_SELECAO, default="classificacao")
    parser.add_argument("--metrica", help="Métrica interna de seleção da tarefa.")
    parser.add_argument("--metadados", type=Path, help="Padrão: metadados.json ao lado do CSV.")
    parser.add_argument("--modelo", default="RandomForest", help="Candidato fixo para as duas condições.")
    parser.add_argument("--ignorar", action="append", help="Coluna de entrada a excluir. Pode ser repetido.")
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--separador", default=",")
    args = parser.parse_args()

    arquivo_metadados = args.metadados or args.dataset.with_name("metadados.json")
    try:
        declaracoes = json.loads(arquivo_metadados.read_text(encoding="utf-8-sig"))
        if not isinstance(declaracoes, dict):
            raise ValueError("Os metadados devem ser um objeto JSON indexado por coluna.")
        env = DataScienceEnv("ComparacaoPreparo", alvo=args.alvo, tarefa=args.tarefa,
                             ignorar=args.ignorar, semente=args.semente)
        env.carregar_dataset("comparar_preparos", args.dataset, metrica=args.metrica,
                             separador=args.separador, metadados=declaracoes)
        resultado = comparar_imputacoes(env, args.modelo)
    except (OSError, ValueError) as erro:
        raise SystemExit(f"Falha na comparação de preparo: {erro}") from erro

    print(json.dumps({"dataset": str(args.dataset), "alvo": args.alvo, "tarefa": args.tarefa,
                      "metadados": {"arquivo": str(arquivo_metadados), "colunas": declaracoes},
                      **resultado}, ensure_ascii=False, indent=2, allow_nan=False))
