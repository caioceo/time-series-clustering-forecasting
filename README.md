# Mineração de séries temporais: AGNES + DTW, Matrix Profile e ARIMA

Trabalho sobre a base **ElectricityLoadDiagrams20112014** (UCI): consumo elétrico de 370 clientes portugueses, a cada 15 minutos, de 2011 a 2014.

Autores: Thiago Domingos V. R. dos Santos, Enzo, Caio.

## Conteúdo

| Arquivo | O que é |
|---|---|
| `pipeline_series_temporais.ipynb` | Notebook com todo o pipeline, já executado (as saídas estão salvas) |
| `requirements.txt` | Bibliotecas necessárias |
| `relatorio/relatorio.pdf` | Relatório final |
| `relatorio/relatorio.tex` | Fonte LaTeX do relatório (usa as figuras de `imagens/`) |
| `imagens/` | Figuras geradas pelo notebook e usadas no relatório |
| `data/raw/electricity.zip` | Base original da UCI (só no zip de entrega; no repositório o notebook baixa sozinho) |

## Como executar

Requisitos: **Python 3.10 a 3.13**. Testado com Python 3.13 no Windows 11 (pandas 2.3 e 3.1).

```bash
# 1. Na pasta extraída, crie e ative um ambiente virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Abra o notebook e rode todas as células (Run All)
jupyter notebook pipeline_series_temporais.ipynb
```

Abra o notebook a partir desta pasta: os caminhos (`data/`, `imagens/`) são relativos a ela.

### O que acontece na primeira execução

- No zip de entrega a base **já vem incluída** em `data/raw/electricity.zip`. O notebook extrai dela o arquivo `LD2011_2014.txt` (~700 MB), sem precisar de internet. Deixe ~1 GB livre em disco.
- Clonando o repositório, a base não vem junto (passa do limite do GitHub): o notebook baixa sozinho da UCI (~260 MB). Se o download falhar, baixe o zip em <https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014> e salve como `data/raw/electricity.zip`.
- A leitura do `.txt` leva cerca de 1 minuto e gera um cache em `data/processed/`. Nas execuções seguintes a base carrega em segundos.
- A execução completa leva cerca de **10 a 15 minutos**, a maior parte na matriz DTW (264 × 264 séries) e na busca de ordens do ARIMA.
- Recomenda-se ter pelo menos **4 GB de RAM livres**.

O pipeline é determinístico (semente fixa, sem amostragem), então os números devem bater com os do relatório.

## Estrutura do notebook

1. Carregamento das bibliotecas e configuração
2. Carregamento da base de dados
3. Análise exploratória (EDA)
4. Pré-processamento (horário de verão, dias copiados pela fonte, zeros, interpolação, agregação, normalização Z global e com janela)
5. Etapa 1: agrupamento hierárquico AGNES com DTW e silhueta
6. Etapa 2: Matrix Profile (motifs, discords e papel da normalização Z)
7. Etapa 3: modelagem ARIMA/SARIMA com previsão na base de teste
8. Conclusões
