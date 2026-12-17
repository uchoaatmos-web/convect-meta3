# CONVECT — Pipeline integrada

Plano Mestre v5, revisão 25/11/2026. Análises de simulações existentes são independentes de novas integrações. CONUS permanece referência; o processamento não seleciona nova física.

## Uso na Snowshark

Python `/usr/bin/python3`, bibliotecas existentes: numpy, pandas, xarray, scipy, netCDF4, matplotlib, PyYAML, pyproj, Pillow. Não instalar geopandas, shapely, cartopy ou wrf-python. Shell: bash, flock, nohup. O YAML contém os caminhos levantados; os casos ainda sem entradas confirmadas não são simulados automaticamente.

```bash
./convect.sh completo C02
./convect.sh status C02
./convect.sh retomar C02
./convect.sh analisar C02 CTRL_REF_CONUS
./convect.sh parametrizacoes C02
./convect.sh sensibilidade C02 QP10
./convect.sh --foreground analisar C02 CTRL_REF_CONUS
```

O comando inicia em segundo plano por padrão. `retomar` repete a última solicitação, reutilizando produtos publicados com as mesmas entradas; uma etapa interrompida antes da publicação é recalculada, não retomada no meio de um arquivo. O lock é por instalação. Logs e argumentos da última execução ficam em `estado/`. `status` mostra o log e se o processo ainda está ativo. O modo `--foreground` é útil para testes. `./convect.sh` abre o menu. Não executar simultaneamente duas instalações.

## Módulos e contratos

- **M2** antes do M1: verifica sequência e amostras críticas, registra `REUTILIZADO` para históricos existentes. M1 verifica todos os registros de superfície e índices. Uma análise nunca inicia WRF quando faltam arquivos; o experimento fica bloqueado e os independentes continuam. `./convect.sh executar C02 EXPERIMENTO` usa o mesmo pulo e só permite novas integrações com receita específica autorizada no YAML.
- **M1** preserva a redução já existente e as fontes originais. Corrige as máscaras a partir dos JSONs aprovados, sem inventar municípios. Novas máscaras ficam em `cartografia/mascaras_dNN.nc` e `observacoes_setorizadas.csv`. Se o JSON real não contiver listas explícitas inequívocas, informa o caminho e o conteúdo no log, e mantém status `PARCIAL`. O M3 usa essas máscaras quando válidas. A alteração de janela ou dos históricos indexados não sobrescreve o produto existente.
- **M3**: diferenças de RAINC e RAINNC, agregação horária, acumulado e pico; negativos/reset invalidam o intervalo sem imputação. Vizinhança circular completa na grade nativa por domínio (média das células); QC de cobertura e pares, MAE/RMSE/bias/quantis e contingência 0,1 e 5 mm/h, séries e sínteses por estação/fase. Superfície, UR2 e perfis nativos T/q/U/V, integral de vapor entre níveis disponíveis, camada até 850 hPa. Não são diagnósticos completos de mecanismos físicos nem validação meteorológica por si só. Perfis nativos não são perfis isobáricos. Ausências, cobertura, fases não cadastradas e variáveis inválidas são registradas.
- **M4**: figuras PNG 300 dpi, precipitação em classes fixas, diferenças divergentes, contornos municipais e estaduais a partir dos arquivos locais; séries, perfis, painéis MAXCAPPI qualitativos, máscaras comuns, contrastes de controles, EXP−CTRL e diferença das respostas, mudança de MAE em pares comuns, relatório técnico e NetCDF/CSV. Não converte PNG em chuva ou refletividade quantitativa. A população congelada B/C_REF não é reconstruída por inferência.

`completo C02` processa os cinco experimentos cadastrados (três controles de 36 h e dois pilotos de 6 h), compara os controles e executa a sensibilidade QP10 de 6 h. O piloto não é a rodada formal de sensibilidade. Os pares de 36 h não disponíveis e outras perturbações não são inventados. Não se compara janela de 6 h a de 36 h. Novos experimentos podem ser cadastrados no YAML sem alteração do Python.

## Execução numérica — estado real

WPS 4.6.0 / WRF 4.8.0: caminhos candidatos explicitados no YAML; apenas os executáveis de geogrid em `/home/uchoa` e real/wrf em `/home/pedrosa` foram observados no levantamento. Os demais candidatos são verificados em tempo de execução. Novas integrações permanecem sem receita habilitada. O módulo implementa staging isolado, geogrid/ungrib/metgrid, aplicação T/q em `met_em` com transição 850–800 hPa, uso de `met_em` perturbados já homologados para superfície/topografia/uso do solo, REAL, WRF, logs de etapas e conferência temporal. Não se afirma que essa cadeia está qualificada para produção.

Para habilitar nova integração, a entrada de experimento deve conter `execucao` com `autorizada: true`, `diretorio_preparado` (pasta independente com namelist.wps, namelist.input, Vtable, GRIBFILEs, tabelas/runtime e configuração efetivamente aprovada), `intervalo_forcamento_h`, `perturbacao`, `mpi` (lista de argumentos explícita), e para T/q, `contrato_met_em_2m_validado: true` após a conferência do esquema. Para SST/LST/TOPO/LANDUSE_HIRES é necessário `met_em_perturbados_aprovados`. O módulo não cria namelists científicos nem interpola novos campos de superfície, não reinicia WRF a partir de checkpoints automaticamente, não substitui a qualificação REAL e não ativa WDM6/novos experimentos por inferência. Nenhum desses campos deve ser preenchido para o teste com históricos existentes.

## Saída

`/mnt/toro_uchoa/dados/CONVECT_META3/PIPELINE_PRODUCAO/` — `processados/CASO/EXP`, `resultados/CASO/EXP/M2`, `M3/<chave>`, `M4/<chave>`, `PARAMETRIZACOES`, `SENSIBILIDADES/QP10`, `ultima_execucao.json`. A chave M3/M4 depende da assinatura de entradas e parâmetros. Não excluir nem sobrescrever resultados científicos originais. Não enviar resultados ao Drive. Relatórios registram falhas/ressalvas; `PARCIAL` é resultado possível, não sucesso científico integral.

## Teste

```bash
/usr/bin/python3 -m unittest discover -s testes -v
```

Teste sintético: arquivos NetCDF, máscara municipal, observações ausentes, radar em ZIP, cálculo de chuva, contingência, diferença de respostas, reuso M2/M3/M4 e detecção de lacuna. O ambiente de desenvolvimento não dispõe de netCDF4: escrita sintética utiliza SciPy; a escrita incremental de produção permanece a ser verificada para os novos experimentos na Snowshark. O C02 CONUS M1 foi previamente executado pela usuária. A leitura integral dos JSONs reais só ocorre na Snowshark.

## Limites científicos

O Plano Mestre v5 está disponível; a proposta e o protocolo multicasos independentes não estão disponíveis integralmente. CAPE/CIN, LCL/LFC, theta-e, cisalhamento, convergência, transporte, brisa, proxy radar/GOES, FSS, SAL, MODE, S/R e sinal/ruído não estão integralmente implementados/qualificados neste pacote. Não são preenchidos com zeros ou proxies improvisados. Os relatórios identificam as omissões e mantêm status parcial. A pipeline analítica é uma entrega funcional parcial, não uma qualificação científica integral nem uma autorização de novas integrações.

### Retomada dos produtos de 15/12/2026 — fechamento do §10

A atualização preserva `convect.sh`, M1, M2, wrfout, produtos reduzidos e os diretórios de resultados já publicados. Antes da substituição do código, o comando de atualização salva em `estado/metadados_codigo_anterior.json` o caminho, tamanho e mtime dos módulos M3/M4 originais. A assinatura anterior é reconstruída com as entradas atuais; somente se coincidir com a pasta anterior e os produtos estiverem presentes, estes são reutilizados por links físicos (ou cópia caso o FS não suporte). Se houver cache anterior incompatível, não reprocessa automaticamente a chuva. O `manifesto.json` novo identifica `base_m3` e `base_m4`. Os produtos novos são publicados em diretórios identificados por fingerprint, sem apagar os anteriores.

Os diagnósticos complementares leem exclusivamente os históricos nos horários inteiros, incluindo a inicialização, e produzem `dNN_ambiente.nc`, `dNN_ambiente_setores.csv`, `dNN_ambiente_perfis.csv` e `dNN_qc_ambiente.csv`. Métodos: theta-e por Bolton; umidade relativa em relação à água líquida; parcela T2/Q2/PSFC a 2 m, expansão seca seguida de pseudo-adiabática saturada por RK4 em log-p; CAPE e CIN pela integração da flutuabilidade virtual, primeiro LFC/EL; sem CAPE integral quando EL não está resolvido. PWAT/IVT: integração em pressão da superfície aproximada aos níveis disponíveis, sem extrapolação ao topo; ventos destagger e rotação quando disponível. Cisalhamento 10 m–1/6 km AGL; convergência conforme fator de mapa; w e solo quando presentes; vento normal à costa mais próxima e w orográfico são proxies cinemáticos, não detecção causal de fenômenos. Hidrometeoros disponíveis são integrados nos níveis nativos. O tratamento de pressão inválida e QVAPOR negativo é por coluna/campo, com denominadores de cobertura; não há substituição por zero. A validação sintética verifica propriedades físicas básicas, não constitui homologação meteorológica contra radiossondagens ou outra biblioteca.

`pares_fases.csv` e métricas de fases/C_REF usam os pares existentes e as definições de referência cadastradas, com coincidência explícita de rede, estação, horário, domínio, raio e suporte. Não se redefine a população B pelo Plano Mestre isolado. `estrutura_chuva_simulada.csv` identifica componentes de chuva nos limiares já cadastrados, áreas, orientação e deslocamento do centro, sem afirmar objetos convectivos observados. M4 produz contrastes ambientais em máscara comum, série de persistência do piloto QP10 e R descritivo para a média horária pareada (denominador nulo fica ausente). S e G9b dependem de amplitude de incerteza plausível e ensaio de ruído compatível; G9a oficial às 14 UTC não cabe no piloto de 6 h. Não se homologam proxies quantitativos de radar/GOES automaticamente. GOES C13 nativo pode ser exibido com DQF=0; radar PNG permanece qualitativo. FSS/SAL/MODE não são calculados sem precipitação em grade adequada. `limitacoes`, `qc_modelo` e `pendencias` separam indisponibilidade de observação, QC e impedimentos de implementação/rastreabilidade. O status operacional não encerra a campanha científica. A grade curvilínea é desenhada por vértices calculados em projeção local métrica, não por bordas inferidas do pcolormesh; a aproximação dos contornos não é um remapeamento dos campos.
