# BDI-VDSAgents

O BDI-VDSAgents investiga até onde agentes BDI com regras explícitas conseguem automatizar tarefas de classificação e regressão tabular sem LLM. O projeto usa MASPY para coordenar três agentes e aplica os princípios de previsibilidade, computabilidade e estabilidade (PCS). [Diretrizes do projeto e protocolo do artigo](AGENTS.md)

## Agentes e fluxo

| Componente | Responsabilidade |
| --- | --- |
| [ExploreAgent](agents/explore_agent.py) | Analisa o treino interno, escolhe o pré-processamento e replaneja quando recebe um diagnóstico do PCS. |
| [PCSAgent](agents/pcs_agent.py) | Audita o preparo e os candidatos. Autoriza o treino, encaminha diagnósticos e certifica os candidatos elegíveis. |
| [ModelAgent](agents/model_agent.py) | Treina os candidatos, pode mudar de plano após uma reprovação e escolhe o modelo entre os aprovados. |

O [ambiente compartilhado](environment/ds_environment.py) carrega os CSVs e mantém as partições de treino e validação. O Explore envia o resultado do preparo ao PCS. Após a aprovação, o PCS autoriza o treino e o Explore libera as variáveis para o Model. O Model envia as métricas de cada candidato ao PCS para auditoria. [Verificação da integração](docs/VerificacaoDoPCS.md)

## Instalação e primeiro teste

Na raiz do clone, use o uv com Python 3.12 ou superior.

```powershell
uv sync --locked
uv run --locked python -X utf8 main.py --tamanho-amostra 1000
```

O comando acima roda uma seleção interna rápida no Bank Churn. Omitir `--tamanho-amostra` usa todo o CSV de treino para a seleção interna. Use `--semente` para reproduzir uma partição e `--help` para listar as opções.

## Execução com outros dados

Passe um CSV rotulado em `--dataset` e informe o alvo em `--alvo`. A tarefa padrão é classificação. O exemplo abaixo usa regressão com avaliação externa e o JSON de metadados da base.

```powershell
uv run --locked python -X utf8 main.py --dataset data/ames_houses/train.csv --alvo SalePrice --tarefa regressao --id-coluna Order --metadados --avaliacao-externa
```

| Opção | Efeito |
| --- | --- |
| `--metrica` | Escolhe a métrica interna. Use `accuracy` para classificação, `roc_auc` para classificação binária ou `r2` para regressão. |
| `--metadados [JSON]` | Lê o JSON indicado ou o `metadados.json` ao lado do CSV. Os metadados são opcionais e aceitam papel, tipo, ausência e formato por coluna. |
| `--ignorar` | Exclui uma coluna. Repita a opção para excluir outras. |
| `--separador` | Define o delimitador do CSV quando ele difere de vírgula. |

### Avaliação externa

Use `--avaliacao-externa` para reajustar o modelo escolhido com o CSV de treino completo e gerar predições a partir de `test.csv`. O sistema salva `predicoes.csv` antes de ler `test_eval.csv` para pontuar. Por padrão, os dois arquivos ficam ao lado do treino. Cada CSV deve ter a chave definida em `--id-coluna`, cujo padrão é `id`. Use `--teste-externo` e `--rotulos-externos` para alterar os caminhos, ou `--alvo-externo` se o gabarito usar outro nome para o rótulo. Os artefatos saem em `resultados/avaliacao-externa/`, com destino configurável por `--saida-externa`.

## Testes e benchmark

```powershell
uv run --locked python -X utf8 -m unittest discover -s tests -v
uv run --locked python -X utf8 -m tools.benchmark --max-tentativas 8
```

O benchmark roda as nove bases e tenta obter cinco saídas válidas por base até o limite informado. Registra VS, ANPS e CS, além dos logs por tentativa. Acrescente `--metadados` para usar o JSON de cada base, ou `--sem-metadados` para explicitar a configuração padrão.

### Ablação pareada para o artigo

Para comparar o fluxo com e sem replanejamento, repita a execução do `main.py` com a mesma configuração e semente, acrescentando `--sem-replanejamento` e usando outro diretório de saída. [Protocolo de comparação](AGENTS.md#comparação-com-o-vdsagents)
