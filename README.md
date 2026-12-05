# BDI-VDSAgents

O projeto usa o MASPY para coordenar três agentes em tarefas supervisionadas com dados tabulares.
O ambiente é gerenciado pelo [uv](https://docs.astral.sh/uv/). Na raiz do clone, execute:

```powershell
uv sync
uv run python -X utf8 main.py
```

O `uv sync` usa um Python 3.12 ou mais novo e instala as dependências fixadas em `uv.lock`. Nos
exemplos abaixo, `python` equivale a `uv run python`.

### Como usar outro dataset

Passe um CSV com cabeçalho e rótulos em `--dataset` e informe a coluna
a prever em `--alvo`. A tarefa padrão é classificação. Para prever
valores numéricos contínuos, passe `--tarefa regressao`.

```powershell
python main.py --dataset data/online_shopping/train.csv --alvo Revenue
python main.py --dataset data/obesity_risks/train.csv --alvo NObeyesdad
python main.py --dataset data/ames_houses/train.csv --alvo SalePrice --tarefa regressao --ignorar Order
```

- `--ignorar` exclui uma coluna da modelagem e pode ser repetido. Sem essa
  opção, o ambiente ignora `id` (sem distinguir maiúsculas de minúsculas)
  ou os identificadores configurados no exemplo de Bank Churn.
- A seleção interna usa todo o CSV de treino por padrão. Para uma rodada
  rápida, passe `--tamanho-amostra 1000`. O valor `0` também usa todas as
  linhas. `--separador` aceita outro delimitador, como `";"`.
- `--metrica` define a métrica de seleção antes do treino. Use `roc_auc` para
  classificação binária, `accuracy` para classificação ou `r2` para regressão.
  O exemplo executado sem `--dataset` usa `roc_auc`. Para um CSV informado,
  os padrões são `accuracy` em classificação e `r2` em regressão.
- O ambiente remove apenas linhas de origem
  inteiramente iguais antes da divisão. Identificadores distintos preservam
  observações que aparentam ser iguais depois do pré-processamento.
- `--semente` (padrão 42) controla a amostra de `--tamanho-amostra`, a divisão
  treino/validação, as amostras bootstrap e o `random_state` de todos os modelos,
  inclusive os acrescentados pela equipe.

Para classificação, o relatório traz acurácia e F1. Com rótulos 0 e 1,
o F1 é da classe 1. Nos demais casos, é a média simples do F1 entre classes.
Para regressão, o ambiente compara Random Forest e Ridge por R², informa RMSE e MAE
e mede estabilidade pela diferença média entre predições de pares de modelos.
Essa diferença é normalizada pelo desvio absoluto médio do alvo no treino
e convertida para a escala de 0 a 1.

A divisão é aleatória. Para séries temporais ou medições repetidas do
mesmo indivíduo, use um protocolo de validação adequado ao problema
antes de interpretar os resultados como desempenho em dados novos.

### Metadados e escolhas de preparo

Quem define o experimento fornece e valida os metadados com o conhecimento
de domínio disponível. O arquivo associa nomes de colunas de entrada a
declarações. O alvo continua sendo informado na CLI. Cada uma das nove bases
do repositório tem um `metadados.json` ao lado de `train.csv`. As colunas
que não aparecem no JSON seguem a inferência usual do ExploreAgent.

- `--metadados` lê `metadados.json` ao lado do CSV de treino escolhido.
- `--metadados caminho.json` lê um arquivo específico.
- `--sem-metadados` executa sem as declarações. Omitir ambas as opções tem o mesmo efeito.

Para comparar as duas condições, use os mesmos dados, alvo, métrica e semente.

```powershell
python main.py --dataset data/ames_houses/train.csv --alvo SalePrice --tarefa regressao --id-coluna Order --semente 42 --avaliacao-externa --metadados
python main.py --dataset data/ames_houses/train.csv --alvo SalePrice --tarefa regressao --id-coluna Order --semente 42 --avaliacao-externa --sem-metadados
```

O relatório externo registra o caminho e o conteúdo do arquivo lido em
`metadados`. O campo vale `null` na execução sem JSON.

```json
{
  "chave": {"papel": "identificador"},
  "acabamento": {"tipo": "categorica", "ausencia": "informativa"},
  "data_medicao": {"tipo": "data", "formato": "%d/%m/%Y"}
}
```

- `papel` aceita `variavel` (padrão), `identificador` ou `ignorar`. Os dois últimos
  excluem a coluna do preparo. Na avaliação externa, `--id-coluna` continua definindo a chave de alinhamento.
- `tipo` aceita `numerica`, `categorica` ou `data`. Sem declaração, o Explore usa o tipo do CSV
  e reconhece texto numérico quando todos os valores presentes no treino interno são convertíveis.
  `formato` é obrigatório para datas. Os atributos usados são mês, dia do mês e dia da semana
  (segunda-feira = 0), com mediana para atributos ausentes ou de datas inválidas.
- `ausencia` descreve o significado de um valor vazio. `desconhecida` é o padrão e mantém
  a imputação usual, como moda para categóricas. `informativa` exige `tipo: categorica`
  e representa o vazio com uma categoria `Missing`. Um valor literal `Missing` tem o mesmo significado.

O Explore registra tipos, ausentes, valores inválidos, cardinalidade, constantes,
quartis e extremos no treino interno. O Plano A usa média nas numéricas e
moda nas categóricas por padrão. A mediana é escolhida a partir de 15% de valores
indisponíveis, ou quando há valores a imputar e ao menos 5% dos valores observados
ficam fora de `Q1 − 1,5 × IQR` a `Q3 + 1,5 × IQR`, com IQR positivo.
O plano exclui entradas sem variação útil, preservando uma entrada se todas forem
constantes ou vazias. A primeira reprovação do PCS aciona a contingência,
com imputação por vizinhos e limitação de extremos nas numéricas com IQR positivo.

Possíveis IDs são sinalizados por unicidade de pelo menos 98%, com no mínimo dez
valores presentes e até 5% sem valor. Para inteiros, a ocupação do intervalo deve
ser de pelo menos 50%. Um possível proxy exige associação de pelo menos 0,98
com o alvo, em ao menos 30 pares completos e 80% do treino. Pearson é usado
para regressão com entradas numéricas e para classificação binária numérica,
e pureza bidirecional para entradas de baixa cardinalidade em classificação.
Esses alertas pedem interpretação de domínio. As exclusões seguem o papel
declarado e as regras de variação do treino. O reajuste externo mantém as
decisões e os níveis do one-hot definidos no treino interno.

Em Ames Houses, `"ausencia": "informativa"` distingue a falta do atributo
de uma qualidade não registrada. A configuração interpreta vazios em `Alley`
como imóvel sem acesso por viela. Em `Bsmt Qual`, `Bsmt Cond` e `BsmtFin Type 1`,
indica imóvel sem porão. A declaração segue a mesma lógica para lareira, garagem,
piscina, cerca e recurso adicional. Colunas com significado ambíguo neste CSV,
como `Bsmt Exposure`, conservam o padrão. [Metadados de Ames](data/ames_houses/metadados.json) · [Dicionário de De Cock](https://github.com/odsti/datasets/blob/main/ames_houses/DataDocumentation.txt)

Em Seoul Bike, o `metadados.json` corresponde aos CSVs do clone. Para exercitar
a coluna `Date` da publicação original, acrescente-a às cópias do treino e do
teste por `ID`, que corresponde à posição de origem começando em 1. Informe as
cópias em `--dataset` e `--teste-externo`, o gabarito em `--rotulos-externos`
e passe `--metadados "data/Seoul Bike Sharing Demand/metadados-com-data.json"`.
Os atributos de calendário preservam os índices das partições. Para avaliar
previsão futura, a divisão e as perturbações precisam respeitar o tempo. [Fonte UCI](https://archive.ics.uci.edu/dataset/560/seoul%2Bbike%2Bsharing%2Bdemand)

### Contrato entre os agentes

O ambiente separa os dados em 75% para treino e 25% para validação interna,
com a semente de `--semente` (padrão 42) e estratificação pelo alvo em classificação. Ambos os planos de
limpeza usam o mesmo treino. Os dados simulados de contingência, o ajuste
da imputação e da codificação, a auditoria da limpeza e as três amostras
bootstrap usam apenas essa partição. Na modelagem, o ambiente aplica o
pré-processamento aprovado à validação e avalia todos os modelos nas mesmas linhas.

Os dados tabulares ficam no ambiente compartilhado. Os agentes trocam metas,
decisões e metadados pelas mensagens abaixo.

| Origem → destino             | Mensagem                                                       | Conteúdo e efeito                                                                                                                                                                                 |
| ----------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Explore → PCS                | `auditar_dados_pre_processados`                              | A tentativa, a estratégia, as dimensões e o resultado das validações (`attempt`, `strategy`, `shape`, `tests_passed`, `report`) seguem para auditoria.                               |
| PCS → Explore                | `adotar_plano_alternativo`                                   | O motivo da primeira reprovação aciona o Plano B.                                                                                                                                                |
| PCS → Explore e Model        | `pre_processamento_reprovado`                                | Uma segunda reprovação encerra a execução antes do treino.                                                                                                                                     |
| PCS → Explore / PCS → Model | `estabilidade_pcs_aprovada` / `autorizacao_para_modelagem` | O Explore pode liberar as features e o Model recebe autorização para treinar.                                                                                                                    |
| Explore → Model              | `matriz_features_aprovadas`                                  | Identifica as features, o alvo, a tarefa e as dimensões. O Model aguarda essa mensagem e a autorização do PCS.                                                                                  |
| Model → PCS / PCS → Model   | `auditar_predicoes_modelos` / `certificacao_pcs_emitida`   | O Model envia as métricas, a estabilidade e o tempo de treino de cada candidato. O PCS devolve a lista de aprovados, e o Model escolhe entre eles por utilidade.                                                                             |
| PCS → Model                  | `replanejar_modelagem`                                       | A reprovação de todos os candidatos aciona outro plano quando o ModelAgent informa que há um disponível para a causa. A mensagem inclui a causa principal e os motivos e causas por candidato. |
| Model → PCS                  | `modelagem_falhou`                                           | Uma exceção no treino encerra os dois agentes. O programa sai com código 1 e informa o plano e o erro.                                                                                           |

O PCS verifica o relatório de limpeza antes de avaliar as três amostras
bootstrap. A estabilidade é 1 menos a metade da diferença absoluta média entre
as matrizes de correlação. O limiar padrão é 0,75.

### Onde alterar cada agente

- **ExploreAgent** em [agents/explore_agent.py](agents/explore_agent.py).
  Ajuste as regras em `decidir_preparo`. `PREPARO_PADRAO` e `PREPARO_CONTINGENCIA`
  também aceitam uma estratégia com um construtor próprio. A função de
  construção recebe as variáveis do treino e retorna um transformador clonável
  pelo scikit-learn. O transformador recebe `X` e `y` no ajuste, funciona
  com `X` na transformação e retorna um DataFrame com índice preservado.
- **ModelAgent** em [agents/model_agent.py](agents/model_agent.py).
  `criar_candidatos(tarefa)` retorna um dicionário de nomes distintos para
  estimadores clonáveis. Para seleção por ROC AUC, os estimadores precisam
  oferecer `predict_proba`. O seletor recebe tarefa, variáveis e alvo do
  treino e retorna nomes de colunas. O ambiente guarda a configuração da
  tentativa e o avaliador reajusta o vencedor com o preparo e a seleção
  correspondentes, inclusive para candidatos com nomes ou parâmetros novos.
  A seleção final fica em `utilidade(auditoria, criterio)`, que devolve um valor
  comparável para cada candidato aprovado, e em `escolher_modelo`.
- **PCSAgent** em [agents/pcs_agent.py](agents/pcs_agent.py).
  Defina os cortes e a política de aprovação em `auditar_predicoes_pcs`. A decisão sobre a
  limpeza fica em `plano_auditar_pre_processamento`. O ambiente fornece
  medidas, e o agente decide sobre aprovação e replanejamento.

Os testes em `tests/test_contrato_agentes.py` executam o programa em cópias
isoladas e alteram um único arquivo de agente por cenário.

### Auditoria por modelo e replanejamento

O PCS verifica a previsibilidade, a estabilidade e a computabilidade de cada
candidato e devolve a lista de aprovados. O treino de cada modelo deve ficar abaixo
de 30 segundos (ajuste com `--limite-tempo-modelo`); um candidato lento é reprovado
sozinho, sem afetar os demais. O ModelAgent escolhe entre os aprovados o de maior
utilidade: primeiro a métrica principal, em empate a estabilidade e depois o menor
tempo de treino. Para classificação, a estabilidade individual
é a fração média de classes preditas iguais entre pares de ajustes bootstrap
nas mesmas linhas de validação. O corte padrão é 0,80.

O ModelAgent guarda o estado da modelagem em crenças (`autorizacao_pcs`,
`features_recebidas`, `modelagem_iniciada`, `reprovacao(causa)` e
`plano_usado(nome)`). A meta `treinar_modelos` tem três planos, e o MASPY executa
o primeiro cujo contexto é verdadeiro:

| Plano                     | Contexto                                                                | Estratégia                                                                                                  |
| ------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `todas_as_variaveis`    | autorização e features recebidas, modelagem não iniciada             | Random Forest e modelo linear com todas as variáveis                                                        |
| `modelos_regularizados` | reprovação por estabilidade, plano ainda não usado                   | Floresta com 100 árvores e folhas de pelo menos 20 linhas; `C=0.1` na logística ou `alpha=10` no Ridge |
| `selecao_de_variaveis`  | qualquer reprovação, ao menos duas variáveis, plano ainda não usado | Metade das variáveis com maior estatística F no treino interno                                             |

O PCS classifica cada reprovação como `previsibilidade`, `estabilidade` ou
`computabilidade`. Ao replanejar, o PCS prioriza as causas com plano disponível
na ordem computabilidade, estabilidade e previsibilidade. Se os planos aplicáveis
se esgotarem, o relatório registra a causa de maior prioridade da reprovação.
A modelagem tem no máximo três tentativas. A lista de variáveis do plano reduzido
fica fixa nos bootstraps, na validação e no reajuste externo. Todos os planos usam
os mesmos clientes, amostras bootstrap e limiares.

Para observar o replanejamento com dados originais e o corte experimental de 0,95, execute

```powershell
py -3.12 -X utf8 main.py --tamanho-amostra 1000 --metrica roc_auc --limiar-estabilidade-modelo 0.95 --avaliacao-externa
```

Com avaliação externa habilitada, o JSON guarda cada tentativa de modelagem, as variáveis,
as métricas, os motivos de reprovação e a mensagem do PCS. Se todos os planos
falharem, o programa grava o histórico, encerra com código 1 e preserva o teste
externo sem leitura ou geração de predições.

Se o treino lançar uma exceção, o ModelAgent envia `modelagem_falhou` ao PCSAgent,
os dois agentes encerram e o programa sai com código 1 e a mensagem
`Falha na modelagem: plano <nome>: <erro>`. Assim o benchmark registra uma falha
imediata em vez de esperar o timeout.

### Verificação da integração

O padrão usa os dados originais.
Use `python main.py --tamanho-amostra 1000 --simular-falhas` para demonstrar a contingência de
limpeza. O ambiente insere, em memória, valores ausentes e um valor extremo
em uma variável numérica do treino interno. Os CSVs e as partições de
validação e teste são preservados. Os bootstraps do PCS fazem parte da
auditoria em ambos os modos.
O parâmetro `--limiar-estabilidade` controla a auditoria de limpeza. Com o
valor 1 e `--tamanho-amostra 1000` no exemplo de Bank Churn, as duas tentativas são reprovadas e o programa
encerra com código 1 e o motivo informado pelo PCS.

Execute `python -m unittest discover -s tests -v` para verificar as partições,
a aprovação direta, a recuperação pelo Plano B e o encerramento por reprovação.

### Avaliação externa nas três bases

```powershell
py -3.12 -X utf8 main.py --avaliacao-externa
py -3.12 -X utf8 main.py --dataset data/obesity_risks/train.csv --alvo NObeyesdad --alvo-externo True --avaliacao-externa
py -3.12 -X utf8 main.py --dataset data/ames_houses/train.csv --alvo SalePrice --tarefa regressao --id-coluna Order --avaliacao-externa
```

Os agentes dividem `train.csv` entre treino interno e validação para escolher
o modelo. Após a certificação, o programa reajusta o preparo e o vencedor
com o mesmo `train.csv` completo, inclusive quando a seleção usou
`--tamanho-amostra`. Ele mantém as colunas escolhidas quando o plano reduzido
vence. Em seguida, gera as predições a partir de `test.csv`, grava
`predicoes.csv` e só então lê `test_eval.csv` para medir o desempenho.

Por padrão, o programa busca `test.csv` e `test_eval.csv` ao lado do treino.
Use `--teste-externo` e `--rotulos-externos` para outros caminhos e
`--alvo-externo` quando a coluna do gabarito tiver outro nome. Os três CSVs
devem trazer a chave configurada em `--id-coluna` (padrão `id`), que é
excluída das variáveis do modelo. O teste fornece as variáveis sem o alvo.
As chaves do teste devem coincidir com as dos rótulos e ser distintas das do treino.

O relatório usa precisão, recall e F1 binários para duas classes, com a
segunda classe na ordenação do modelo como positiva. Nesse caso, o CSV de
predições inclui `probabilidade_classe_positiva` e o avaliador calcula AUC
quando as duas classes aparecem no gabarito. Em multiclasse, usa média macro.
Em regressão, calcula RMSE, MAE e R². O NPS individual é gravado no
`relatorio.json`. As saídas ficam em `resultados/avaliacao-externa/`, com opção
de alterar o destino via `--saida-externa`.

### Benchmark dos nove datasets

```powershell
py -3.12 -X utf8 -m tools.benchmark --max-tentativas 8
```

Passe `--metadados` para usar o JSON de cada base ou `--sem-metadados` para
executar a condição padrão. Cada condição grava um resumo separado. Compare
as tentativas das mesmas bases e sementes para avaliar o efeito das declarações.

O executor chama `main.py --avaliacao-externa` para cada tentativa,
com dados de treino completos, sem simulação e com as configurações padrão
de seleção e auditoria. Cada base para ao obter cinco saídas válidas ou
atingir o limite de tentativas. O timeout padrão é de 180 segundos por
execução e pode ser ajustado com `--timeout`.

Uma saída válida precisa de código de saída zero, NPS externo finito e um
CSV com uma predição por registro do teste. Uma troca de plano conta dentro
da mesma tentativa. Falhas entram no denominador de VS. ANPS é a média
dos cinco NPS válidos, acompanhada pelo desvio-padrão populacional. CS
é a média de VS e ANPS. Para uma base incompleta, o resumo mostra o VS
observado e deixa ANPS, desvio-padrão e CS sem valor.

A pasta `resultados/avaliacao-externa/benchmark-9-*` contém o log e os
artefatos de cada tentativa. O arquivo `resumo.json` é atualizado ao fim
de cada execução. A tentativa *n* usa `--semente 41+n`; a primeira repete o
padrão 42. O desvio-padrão descreve a variação entre essas sementes.

[Protocolo experimental do VDSAgents](https://arxiv.org/html/2510.24339v2#S4)
