# Diretrizes do BDI-VDSAgents

## Objetivo e escopo

O projeto avalia até onde um sistema BDI com regras explícitas e sem LLM consegue automatizar tarefas tabulares supervisionadas e obter resultados comparáveis aos do VDSAgents. O protótipo cobre classificação e regressão com três agentes MASPY. Use o mesmo fluxo para bases novas e configure as particularidades dos dados na entrada. Limite as conclusões do artigo às tarefas e condições avaliadas.

Use o VDS como referência para previsibilidade, computabilidade e estabilidade (PCS), e o VDSAgents como referência para o protocolo experimental e a comparação. Identifique no artigo e nos relatórios as adaptações feitas neste projeto e as hipóteses que ainda precisam de teste. [VDS](https://arxiv.org/html/1901.08152) · [VDSAgents](https://arxiv.org/html/2510.24339v2#S4)

## Responsabilidades no código

| Componente | Responsabilidade |
| --- | --- |
| `agents/explore_agent.py` | Examinar o treino, escolher e aplicar estratégias de preparo e liberar as features após aprovação do PCS. |
| `agents/model_agent.py` | Aguardar as features e a autorização, propor candidatos, replanejar e escolher por utilidade entre os aprovados. |
| `agents/pcs_agent.py` | Auditar o preparo e cada candidato, emitir diagnósticos, solicitar replanejamento e certificar os candidatos elegíveis. |
| `environment/ds_environment.py` | Carregar e particionar os dados, manter o estado compartilhado e executar operações pedidas pelos agentes. |
| `main.py` e `tools/avaliacao_externa.py` | Orquestrar a execução e, após a seleção, reajustar o candidato certificado e pontuar as predições externas. |
| `tools/benchmark.py` | Rodar o fluxo padrão nas nove bases e registrar tentativas, falhas e métricas agregadas. |

Mantenha as políticas no agente responsável, as operações compartilhadas no ambiente ou em `tools/` e as decisões observáveis nas mensagens e nos logs do MASPY. Mudanças em mensagens ou artefatos exigem uma verificação de integração pelo `main.py`.

### Contrato entre os agentes

| Origem e destino | Contrato |
| --- | --- |
| Explore → PCS | `auditar_dados_pre_processados` leva a tentativa, a estratégia e os resultados dos testes de integridade. |
| PCS → Explore | `adotar_plano_alternativo` leva o diagnóstico aplicável. `estabilidade_pcs_aprovada` libera o envio das variáveis. |
| PCS e Explore → Model | O Model aguarda `autorizacao_para_modelagem` e `matriz_features_aprovadas` antes de treinar. |
| Model → PCS | `auditar_predicoes_modelos` leva as métricas, a estabilidade, o tempo por candidato e os planos disponíveis. `modelagem_falhou` encerra a auditoria em caso de exceção. |
| PCS → Model | `replanejar_modelagem` indica a causa com plano aplicável. `certificacao_pcs_emitida` leva a lista de aprovados e o histórico. |
| PCS → Explore e Model | `pre_processamento_reprovado` encerra o fluxo quando o preparo falha e não há plano aplicável. |

## Contrato dos dados e avaliação externa

- Receba um CSV de treino rotulado e uma definição explícita de alvo, tarefa e métrica do experimento. Registre a configuração efetiva quando a CLI aplicar padrões. Declare a chave e as exclusões quando exigidas pela base.
- Separe treino e validação antes de ajustar imputação, codificação, escala ou seleção de variáveis. Estime diagnósticos e ajuste transformadores no treino. Use a validação interna para comparar candidatos. Em validação cruzada, reajuste o preparo no treino de cada dobra.
- Para avaliação externa, use as features de `test.csv` e os rótulos de `test_eval.csv`, com chaves únicas e preenchidas. As chaves do teste devem coincidir com as dos rótulos e ser disjuntas das chaves de treino.
- Fixe a estratégia de preparo, as variáveis e a configuração do candidato aprovado antes de reajustar no CSV completo de treino. Grave as predições de `test.csv` antes de abrir os rótulos externos. Use essa pontuação para relatar desempenho. Quando ela já tiver orientado mudanças, reserve dados independentes para uma avaliação confirmatória.
- A divisão interna atual é aleatória. Declare grupo ou tempo quando forem relevantes e use partições compatíveis antes de sustentar resultados de generalização para novos indivíduos ou períodos. Aplique o mesmo cuidado às perturbações.

- Os metadados opcionais são indexados por coluna. `papel` aceita `variavel`, `identificador` ou `ignorar`. `tipo` aceita `numerica`, `categorica` ou `data`. Datas exigem `formato`, como `%d/%m/%Y`. Em categóricas, use `ausencia: informativa` para representar vazios como `Missing`. A chave externa é declarada por `--id-coluna`.

## Pendências para o artigo

### Limpeza sem LLM

O Explore já calcula no treino o perfil de tipos, ausentes, cardinalidade, quantis e extremos. Usa média ou mediana nas numéricas, moda nas categóricas e `Missing` para ausências declaradas informativas. Preserve no log as evidências usadas para escolher cada estratégia.

Em Ames Houses, compare moda e `Missing` com o mesmo candidato e partição. Use o dicionário de dados para distinguir ausência de um atributo de valor desconhecido. Em Seoul Bike, o preparo já extrai atributos de calendário de datas declaradas. Valide em partições cronológicas antes de interpretar a tarefa como previsão futura. Relate efeitos na cobertura, estabilidade, desempenho e custo.

### Escopo sem Define-Agent

O operador fornece alvo, tarefa e informações de domínio. O Explore verifica colunas constantes e emite alertas sobre possíveis IDs, proxies do alvo e colinearidade extrema. Preserve coluna, evidência, limiar e quantidade de registros usados para estimar associação. Colunas disponíveis só após a previsão e proxies do alvo exigem informação de domínio. Descreva no artigo quais decisões foram fornecidas pelo operador e quais foram tomadas pelos agentes.

### Perturbações e auditoria antes da modelagem

O PCS verifica a integridade e reajusta o preparo em reamostragens do treino. Mede `S_dados` entre reamostragens com o mesmo preparo e `S_limpeza` entre preparos na mesma reamostragem, quando há contraste aplicável. O escore usa `1 − média(|Rᵢ − Rⱼ|) / 2` sobre correlações finitas entre variáveis distintas e comparáveis. O menor escore aplicável resume a estabilidade pré-modelagem. [Verificação da auditoria PCS](docs/VerificacaoDoPCS.md)

Fixe limiares e orçamento de perturbações no desenvolvimento interno, justifique a reamostragem conforme a estrutura da base e reporte os componentes separadamente. Cubra aprovação, replanejamento e encerramento por esgotamento em testes. Verifique que o ModelAgent só inicia o treino depois da autorização. [Perturbações no VDS](https://arxiv.org/html/1901.08152#S2.SS4)

### Replanejamento BDI guiado por diagnóstico

O PCS emite diagnósticos com etapa, código, evidência, limiar e alvo. O Explore usa o diagnóstico para acionar um plano aplicável ao preparo. Na modelagem, o PCS audita cada candidato e só solicita um novo plano quando todos falham e há uma estratégia disponível. Preserve mensagens, crenças, planos e desfechos nos relatórios.

Verifique que diagnósticos distintos acionam planos distintos nas mesmas condições. Compare também com uma sequência fixa de estratégias em Python, mantendo os candidatos e o limite de tentativas, para medir o ganho específico do replanejamento.

### Previsibilidade e catálogo de modelos

Compare o catálogo atual com uma busca limitada que inclua um modelo linear, uma floresta e um modelo de boosting. Use a mesma política de candidatos e orçamento em todas as bases compatíveis. Avalie os candidatos nas mesmas partições e ajuste o preparo e a seleção de variáveis somente no treino de cada dobra quando usar validação cruzada.

O catálogo do ModelAgent tem um modelo linear, uma floresta sem limite de profundidade e HistGradientBoosting, com versões regularizadas no plano de estabilidade. A floresta treina em paralelo e prevê em sequência para manter as predições reproduzíveis. Com Explore, PCS, limiares e partições fixos, numa execução com semente 42, o Coupon passou a ser certificado e o NPS externo não caiu em nenhuma das nove bases. Esse resultado já usou o teste externo: confirme com as cinco saídas válidas do benchmark e, se possível, com dados independentes. Compare qualidade externa, execuções válidas, estabilidade e custo frente ao catálogo anterior. O VDSAgents reporta desempenho agregado, e seu código público documenta o espaço de busca solicitado nos prompts. [Prompt de modelagem do VDSAgents](https://github.com/fengzer/VDSAgents/blob/main/prompts/prediction_inference_prompts.py#L52-L102)

### Comparação com o VDSAgents

- Congele versões das nove bases, partições, configurações, sementes, critérios de validade, limiares e orçamento de tempo, tentativas e perturbações. Registre diferenças de tarefa, partição e agregação de métricas frente ao artigo. Identifique o modelo de linguagem e a configuração ao usar números publicados como referência.
- Publique por base e condição as tentativas, as saídas válidas, as falhas e seus motivos, VS, NPS por saída, ANPS com desvio-padrão e CS. Diferencie rejeições do PCS, erros técnicos e timeouts. Inclua a métrica externa da tarefa, a estabilidade de preparo e de predição, o tempo por etapa e por execução e os replanejamentos. Informe os custos disponíveis e as condições de medição.
- Use `VS = saídas válidas / tentativas`, `ANPS = média dos NPS válidos` e `CS = (VS + ANPS) / 2`. O executor atual busca cinco saídas válidas por base. Se atingir o limite antes, publique a completude e o VS observado, mantendo ANPS e CS oficiais sem valor. Uma troca de plano integra a tentativa que a acionou.
- Reporte VS e ANPS ao lado de CS. Um VS alto pode refletir o menor risco de erro de execução em código fixo. Compare qualidade preditiva, estabilidade e custo separadamente e explicite o efeito do contrato de entrada fornecido ao protótipo.
- Faça uma ablação pareada com e sem replanejamento BDI-PCS, mantendo preparo inicial, candidatos, cortes da auditoria, dados e sementes iguais. Na versão sem replanejamento, preserve a auditoria e encerre quando o plano inicial for reprovado. Atribua diferenças nessa ablação à disponibilidade de replanejamento. Trate comparações com o sistema publicado como evidência entre sistemas que diferem em mais de um componente. [Protocolo e ablação do VDSAgents](https://arxiv.org/html/2510.24339v2#S4)

## Verificação de mudanças

Execute na raiz do clone, com Python 3.12 ou superior e dependências instaladas conforme o README.

```powershell
uv run python -X utf8 -m unittest discover -s tests -v
uv run python -X utf8 main.py --avaliacao-externa
uv run python -X utf8 -m tools.benchmark --max-tentativas 8
```

- Use `--tamanho-amostra 1000` para rodadas rápidas. O benchmark usa o treino completo e dados originais. Reserve `--simular-falhas` para testes de contingência em separado.
- Para mudanças transversais, verifique o fluxo em Bank Churn, Obesity Risks e Ames Houses, que cobrem classificação binária, multiclasse e regressão. Mantenha cobertura de CSV configurável e use as nove bases para o protocolo do artigo.
- Guarde logs, configurações, predições e relatórios junto dos resultados da execução. Relate bases reprovadas e execuções fora do orçamento, inclusive quando não houver métricas externas.

## Convenções de contribuição

- Prefira comentários curtos apenas em pontos críticos. Mantenha comentários e docstrings sem emojis e sem referências à conversa em que foram escritos.
- Faça commit somente quando solicitado. Confira `remote.origin.url`, `user.name` e `user.email` antes de preparar o commit. Para o remoto deste repositório, a identidade é `caduobristo <cadu123obristo@gmail.com>`. Corrija divergências apenas na configuração local.
- Use um título em uma linha no formato `<tipo>(<escopo>): <descrição no imperativo>`, com descrição em minúsculas e sem ponto final. Acrescente `#<número>` quando houver uma issue associada. O envio ao remoto cabe ao usuário.
