# Verificação da auditoria PCS

Execuções locais em 5 de dezembro de 2026, com Python 3.12.10, pandas 3.1.1 e
scikit-learn 1.9.1. A branch `feat/pcs-agent` parte de `feat/explore-agent`
(`6343b48`). Os relatórios, comandos e logs desta rodada ficam em
`resultados/avaliacao-externa/pcs-agent/`. Os tempos são de relógio e refletem
o ambiente local, com a suíte em execução concorrente na rodada das bases.
[Comandos, tempos totais e caminhos](../resultados/avaliacao-externa/pcs-agent/execucoes.json)

## Desenvolvimento do limiar

O corte provisório de `0,95` para as duas dimensões foi fixado antes de pontuar
o teste externo. No desenvolvimento, o preparo foi ajustado e auditado só no
treino interno de amostras de 1.000 linhas, com metadados e sementes 42 a 44.
Em Bank Churn, Ames Houses e Seoul Bike, `S_dados` variou de 0,9773 a 0,9841.
Nos casos com contraste numérico, `S_limpeza` variou de 0,9982 a 1,0000.

No caso sintético com um ponto de alta influência, o corte reprovou a
amostragem em 9 das 10 sementes. No caso sintético com imputações divergentes,
`S_limpeza` ficou entre 0,6923 e 0,7072 e `S_dados` permaneceu acima do corte
nas dez sementes. A calibração também registra o escore anterior, que incluía
a diagonal e substituía correlações indefinidas por zero. Na semente 42 do caso
de amostragem, o escore anterior foi 0,8279 e o novo, 0,6557. O corte 0,95
mantém folga de 0,0273 em relação ao menor escore observado nos três dados
originais durante o desenvolvimento. [Configurações e medições](../resultados/avaliacao-externa/pcs-agent/calibracao.json)

## Dados originais

As quatro execuções usaram os CSVs completos do clone, semente 42 e o
`metadados.json` de cada base. Todas tiveram aprovação direta do preparo e
certificação no plano inicial de modelagem. `S_limpeza` ficou indisponível por
ausência de contraste de imputação numérica em Bank Churn e Obesity Risks.

| Base | Treino / validação | `S_dados` | `S_limpeza` | Preparo / auditoria / modelagem / total (s) | Modelo e métrica externa | Log |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Bank Churn | 80.454 / 26.818 | 0,99784 | Não aplicável | 0,294 / 0,836 / 6,007 / 13,290 | Random Forest, AUC 0,86537 | [Log](../resultados/avaliacao-externa/pcs-agent/bank-churn/terminal.log) |
| Ames Houses | 1.428 / 476 | 0,98758 | 0,99999 | 0,110 / 1,191 / 1,474 / 5,499 | Ridge, R² 0,82983 | [Log](../resultados/avaliacao-externa/pcs-agent/ames-houses/terminal.log) |
| Seoul Bike | 4.599 / 1.533 | 0,99061 | 0,99919 | 0,050 / 0,128 / 0,967 / 4,633 | Random Forest, R² 0,68330 | [Log](../resultados/avaliacao-externa/pcs-agent/seoul-bike/terminal.log) |
| Obesity Risks | 10.183 / 3.395 | 0,99410 | Não aplicável | 0,059 / 0,170 / 1,546 / 4,738 | Regressão logística, acurácia 0,86671 | [Log](../resultados/avaliacao-externa/pcs-agent/obesity-risks/terminal.log) |

Seoul Bike usou divisão aleatória de 75%/25% com semente 42, sem estratificação,
com a coluna `ID` excluída das variáveis. O `train.csv` do clone não contém
`Date`. Os bootstraps foram de linhas individuais. O desempenho mede a
generalização na partição fornecida, sem avaliação de previsão futura.
[Relatório de Seoul Bike](../resultados/avaliacao-externa/pcs-agent/seoul-bike/Seoul%20Bike%20Sharing%20Demand-tvil4ukl/relatorio.json)

## Caminhos da auditoria

- **Aprovação direta.** As execuções com dados originais emitiram
  `estabilidade_pcs_aprovada` e autorizaram a modelagem sem diagnóstico de
  reprovação. [Relatório de Bank Churn](../resultados/avaliacao-externa/pcs-agent/bank-churn/bank_churn-sjo0gs9j/relatorio.json)
- **Replanejamento por diagnóstico.** Em Bank Churn com 1.000 linhas e simulação,
  `extremo_residual` registrou máximo de 4.240 em `CreditScore` frente ao limite
  de 1.151,86. O diagnóstico acionou `plano_b_contingencia_knn_iqr` e a segunda
  auditoria aprovou. `S_dados` passou de 0,97839 a 0,97758 e `S_limpeza`, de
  0,99998 a 0,99689. As auditorias levaram 0,078 s e 0,129 s. A execução levou
  6,185 s e saiu com código 0. [Log](../resultados/avaliacao-externa/pcs-agent/replanejamento/terminal.log) · [Relatório](../resultados/avaliacao-externa/pcs-agent/replanejamento/bank_churn-n12o1yzl/relatorio.json)
- **Reprovação final antes do treino.** Em Bank Churn com 1.000 linhas e corte
  1, `estabilidade_amostragem_baixa` indicou `Gender_Male` e acionou
  `plano_reduzir_variavel_instavel`. `S_dados` passou de 0,97733 a 0,97825.
  As auditorias levaram 0,036 s e 0,037 s. A execução saiu com código 1 após
  3,312 s, sem autorização, treino ou predições externas.
  [Log](../resultados/avaliacao-externa/pcs-agent/reprovacao-final/terminal.log) · [Relatório](../resultados/avaliacao-externa/pcs-agent/reprovacao-final/bank_churn-gxzjlg80/relatorio.json)

Um ensaio sintético de sensibilidade à imputação também percorreu o `main.py`.
O preparo inicial obteve `S_dados = 0,99137` e `S_limpeza = 0,89799`. O PCS
emitiu `estabilidade_limpeza_baixa` para `x`. Após a retirada de `x`, o
preparo foi aprovado com `S_dados = 0,99147` e sem contraste numérico aplicável.
[Log do ensaio sintético](../resultados/avaliacao-externa/pcs-agent/sensibilidade-imputacao.log)

## Ablação pareada

O controle `--sem-replanejamento` manteve os escores e o diagnóstico da
primeira auditoria no caso simulado. Ele encerrou após 3,315 s com código 1 e
histórico de modelagem vazio. O ensaio verifica o comportamento da condição
de controle. A ablação nas bases do artigo seguirá a lista fixa de sementes
e as condições descritas no README. [Log do controle](../resultados/avaliacao-externa/pcs-agent/ablacao-sem-replanejamento/terminal.log) · [Protocolo pareado](../README.md#ablação-pareada-para-o-artigo)

## Suíte e benchmark

A suíte completa passou com 43 testes em 175,296 s. O CSV sintético do teste
de avaliação externa recebeu uma segunda variável para exercitar a avaliação
após a auditoria. Um teste de integração próprio verifica a reprovação por
falta de pares comparáveis quando há uma única variável.
[Log da suíte](../resultados/avaliacao-externa/pcs-agent/suite-final.log)

O benchmark das nove bases foi executado sem metadados, com os dados completos
e limite de oito tentativas por base. Oito bases atingiram cinco saídas válidas.
In-Vehicle Coupon Recommendation terminou com 0/8 saídas válidas e VS de 0.
Na semente 42, o preparo obteve 0,99316, mas a maior acurácia interna entre
os candidatos e planos foi 0,6735, abaixo do corte de 0,70. As oito tentativas
foram encerradas na modelagem, com ANPS e CS indisponíveis para essa base.
[Log do benchmark](../resultados/avaliacao-externa/pcs-agent/benchmark.log) · [Resumo das tentativas](../resultados/avaliacao-externa/pcs-agent/benchmark-9-7t_fax39/resumo.json)
