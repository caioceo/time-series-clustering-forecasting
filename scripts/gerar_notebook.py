"""Gera o notebook `pipeline_series_temporais.ipynb` a partir das células definidas aqui.

Manter o conteúdo do notebook neste script facilita revisar diffs no git.
Uso:  python scripts/gerar_notebook.py
"""
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]
cells = []


def md(texto: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(texto.strip("\n")))


def code(texto: str) -> None:
    cells.append(nbf.v4.new_code_cell(texto.strip("\n")))


# =============================================================================
# 0. Capa
# =============================================================================
md(r"""
# Mineração de Séries Temporais: Agrupamento, Matrix Profile e Previsão

**Base:** *ElectricityLoadDiagrams20112014* (UCI Machine Learning Repository)

Pipeline do notebook:

| # | Seção | O que é feito |
|---|-------|---------------|
| 1 | Bibliotecas e configuração | imports, parâmetros globais, semente |
| 2 | Carregamento da base | download (se necessário), leitura e cache |
| 3 | EDA | estrutura, ausentes, duplicatas, regularidade do índice, zeros, sazonalidade |
| 4 | Pré-processamento | limpeza, incoerências temporais, regularização, agregação, interpolação, normalização |
| 5 | Etapa 1 | AGNES + DTW, dendrograma, silhueta para vários *k* |
| 6 | Etapa 2 | Matrix Profile (stumpy): *motifs*, *discords*, efeito da normalização Z |
| 7 | Etapa 3 | ACF/PACF, ADF, diferenciação, ARIMA, diagnóstico de resíduos e previsão |
| 8 | Conclusões | síntese dos resultados |

O notebook roda de ponta a ponta (`Kernel > Restart & Run All`). Na primeira execução ele baixa a base (~260 MB).
""")

# =============================================================================
# 1. Bibliotecas
# =============================================================================
md(r"""
## 1. Carregamento das bibliotecas e configuração

- **pandas / numpy**: manipulação das séries.
- **matplotlib / seaborn**: gráficos.
- **tslearn**: matriz de distâncias DTW (implementação em numba, com banda de Sakoe-Chiba).
- **scipy / scikit-learn**: AGNES (`linkage`), dendrograma e coeficiente de silhueta.
- **stumpy**: Matrix Profile.
- **statsmodels**: ACF/PACF, teste ADF, ARIMA e testes de resíduos.
""")

code(r"""
import time
import urllib.request
import warnings
import zipfile
from itertools import product
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import stumpy
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_samples, silhouette_score
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller
from tslearn.metrics import cdist_dtw

warnings.filterwarnings("ignore")
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.figsize": (14, 4), "figure.dpi": 100, "axes.titleweight": "bold"})

SEED = 42
np.random.seed(SEED)
""")

code(r"""
# ---------------------------------------------------------------------------
# Parâmetros globais do pipeline (alterar aqui, não no meio do código)
# ---------------------------------------------------------------------------
URL_BASE = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
DIR_RAW = Path("data/raw")
DIR_PROC = Path("data/processed")
ARQ_TXT = DIR_RAW / "LD2011_2014.txt"
ARQ_ZIP = DIR_RAW / "electricity.zip"
ARQ_CACHE = DIR_PROC / "ld2011_2014_bruto.pkl"

# Pré-processamento
PERIODO_INICIO = "2012-01-01"      # em 2011 muitos clientes ainda não estavam ligados
PERIODO_FIM = "2014-12-31"
MIN_ZEROS_FALHA = 96               # >= 1 dia (96 x 15 min) zerado = falha de medição, não consumo real
LIMITE_INTERP_15MIN = 8            # interpola no máximo 2 h seguidas de lacuna
MAX_FRAC_AUSENTE = 0.01            # cliente com > 1% de lacunas no período é descartado
JANELA_ZNORM = 28                  # janela (dias) da normalização Z móvel

# Etapa 1: AGNES + DTW
RAIO_DTW = 7                       # banda de Sakoe-Chiba (dias): permite deslocar até 1 semana
FAIXA_K = range(2, 11)

# Etapa 2: Matrix Profile
ANO_MP = "2014"

# Etapa 3: ARIMA
H_TESTE = 56                       # 8 semanas reservadas para teste
SAZONALIDADE = 7                   # período semanal em dados diários

DIR_IMG = Path("imagens")             # figuras usadas no relatório LaTeX
DIR_PROC.mkdir(parents=True, exist_ok=True)
DIR_IMG.mkdir(parents=True, exist_ok=True)


def salvar(nome):
    # Salva a figura atual em imagens/<nome>.png (nome=None não salva).
    if nome:
        plt.gcf().savefig(DIR_IMG / f"{nome}.png", dpi=200, bbox_inches="tight")
""")

# =============================================================================
# 2. Carregamento
# =============================================================================
md(r"""
## 2. Carregamento da base de dados

### 2.1 Fonte e justificativa

**ElectricityLoadDiagrams20112014**, UCI ML Repository (Trindade, 2015), DOI [10.24432/C58C86](https://doi.org/10.24432/C58C86).

Consumo elétrico de **370 clientes** de uma distribuidora portuguesa, medido a cada **15 minutos**, de 01/01/2011 a 01/01/2015. A base atende ao que o trabalho pede:

- **Várias séries inter-relacionadas**: 370 clientes no mesmo período e na mesma rede, o que permite agrupar por formato de consumo (Etapa 1).
- **Vários componentes temporais**: sazonalidade diária (dia × noite), semanal (dias úteis × fim de semana), anual (inverno × verão) e tendência de longo prazo por cliente.
- **Problemas reais de qualidade**: clientes que entram na base depois de 2011 (zeros iniciais), falhas de medição e as distorções do horário de verão. Isso dá material concreto para a etapa de tratamento.

### 2.2 Dicionário de variáveis

| Variável | Tipo | Significado |
|---|---|---|
| índice (1ª coluna, sem nome) | `datetime`, passo de 15 min | Fim do intervalo de 15 min da medição. `2011-01-01 00:15:00` cobre 00:00–00:15. |
| `MT_001` … `MT_370` | `float` | Potência média do cliente *i* no intervalo, em **kW**. Para obter energia (kWh) do intervalo divide-se por 4. |

Observações da documentação original:
- Não há valores ausentes declarados; clientes criados depois de 2011 aparecem com **zero** antes da entrada.
- No dia da mudança para o horário de verão (março, dia com 23 h) os valores entre 1h e 2h são **zero** para todos os clientes.
- No dia da volta ao horário normal (outubro, dia com 25 h) os valores entre 1h e 2h **somam duas horas** de consumo.
""")

code(r"""
def obter_base() -> Path:
    # Baixa e extrai a base apenas se o .txt ainda não existir localmente.
    DIR_RAW.mkdir(parents=True, exist_ok=True)
    if not ARQ_TXT.exists():
        if not ARQ_ZIP.exists():
            print("Baixando a base da UCI (~260 MB)...")
            urllib.request.urlretrieve(URL_BASE, ARQ_ZIP)
        with zipfile.ZipFile(ARQ_ZIP) as z:
            z.extractall(DIR_RAW)
    return ARQ_TXT


def ler_base(caminho: Path) -> pd.DataFrame:
    # O arquivo usa ';' como separador e ',' como decimal (padrão europeu).
    # Lê em float32 para caber com folga na memória (140 mil linhas x 370 colunas).
    colunas = pd.read_csv(caminho, sep=";", nrows=0).columns
    tipos = {c: np.float32 for c in colunas[1:]}       # a 1ª coluna (datas) fica como texto
    df = pd.read_csv(caminho, sep=";", decimal=",", index_col=0, dtype=tipos)
    df.index = pd.to_datetime(df.index)
    df.index.name = "timestamp"
    return df


t0 = time.time()
if ARQ_CACHE.exists():
    df_raw = pd.read_pickle(ARQ_CACHE)
else:
    df_raw = ler_base(obter_base())
    df_raw.to_pickle(ARQ_CACHE)          # leitura do .txt leva ~1 min; o cache leva segundos
print(f"Base carregada em {time.time() - t0:.1f} s  ->  {df_raw.shape[0]:,} linhas x {df_raw.shape[1]} clientes")
df_raw.iloc[:5, :8]
""")

# =============================================================================
# 3. EDA
# =============================================================================
md(r"""
## 3. Análise exploratória (EDA)

Antes de mexer nos dados, levantamos o que precisa ser tratado: tipos, intervalo de datas, ausentes, duplicatas, regularidade do índice, zeros e padrões sazonais.
""")

md("### 3.1 Estrutura, tipos e período coberto")

code(r"""
print("Período:", df_raw.index.min(), "->", df_raw.index.max())
print("Tipos das colunas:", df_raw.dtypes.value_counts().to_dict())
print(f"Memória: {df_raw.memory_usage(deep=True).sum() / 1e6:.0f} MB")

# Estatísticas do consumo médio (kW) por cliente: mostra a enorme diferença de escala entre clientes
media_cliente = df_raw.mean()
media_cliente.describe().to_frame("consumo médio por cliente (kW)").T
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(media_cliente, bins=60, ax=axes[0], color="#4C72B0")
axes[0].set(title="Consumo médio por cliente (escala linear)", xlabel="kW", ylabel="nº de clientes")
sns.histplot(np.log10(media_cliente[media_cliente > 0]), bins=60, ax=axes[1], color="#4C72B0")
axes[1].set(title="Consumo médio por cliente (log10)", xlabel="log10(kW)", ylabel="nº de clientes")
plt.tight_layout(); plt.show()
""")

md(r"""
O consumo médio varia em várias ordens de grandeza entre clientes (residências pequenas até indústrias). Para comparar **formatos** de curva no agrupamento, as séries precisarão ser normalizadas (seção 4.9); sem isso a distância seria dominada pela escala.
""")

md("### 3.2 Valores ausentes e duplicatas")

code(r"""
n_ausentes = int(df_raw.isna().sum().sum())
n_ts_duplicados = int(df_raw.index.duplicated().sum())
n_linhas_duplicadas = int(df_raw.duplicated().sum())

print(f"Valores ausentes (NaN):          {n_ausentes}")
print(f"Timestamps duplicados:           {n_ts_duplicados}")
print(f"Linhas com valores idênticos:    {n_linhas_duplicadas}")
""")

md(r"""
- Não há `NaN` explícito, mas isso não quer dizer que não haja ausência: a base registra "sem dado" como **zero** (ver 3.4).
- Não há timestamps repetidos.
- Também não há linhas inteiras repetidas.

Esses testes olham a base inteira de uma vez. Uma duplicata pode estar escondida **dentro de cada cliente**: um dia inteiro (96 medições) idêntico ao dia anterior ou ao mesmo dia da semana anterior. Com medições contínuas em kW e 4 casas decimais, a chance de 96 valores coincidirem por acaso é nula. Isso indica que a distribuidora preencheu falhas copiando dias.
""")

code(r"""
def detectar_dias_copiados(df: pd.DataFrame, defasagens=(1, 7)) -> np.ndarray:
    # Matriz (dias x clientes) com True onde o dia inteiro (96 registros) é idêntico ao dia `lag` antes.
    # Exige consumo > 0 para não contar dias zerados (clientes ainda inativos).
    # Supõe que o df começa à meia-noite e tem dias completos de 96 registros.
    n_dias = len(df) // 96
    v = df.to_numpy()[: n_dias * 96].reshape(n_dias, 96, df.shape[1])
    copiado = np.zeros((n_dias, df.shape[1]), dtype=bool)
    for lag in defasagens:
        igual = np.all(v[lag:] == v[:-lag], axis=1) & (np.nansum(v[lag:], axis=1) > 0)
        copiado[lag:] |= igual
    return copiado


# Para a EDA, alinhamos os dias deslocando o timestamp em 15 min (detalhes em 4.2)
bruto_alinhado = df_raw.set_axis(df_raw.index - pd.Timedelta(minutes=15))
copias = detectar_dias_copiados(bruto_alinhado)
dias_eda = pd.date_range(bruto_alinhado.index[0].normalize(), periods=copias.shape[0], freq="D")
copias_por_dia = pd.Series(copias.sum(axis=1), index=dias_eda)

print(f"Cliente-dias copiados: {copias.sum():,} | clientes afetados: {(copias.sum(axis=0) > 0).sum()}")
print("Datas com mais cópias:")
print(copias_por_dia.sort_values(ascending=False).head(5).to_string())

fig, ax = plt.subplots(figsize=(14, 3))
ax.bar(copias_por_dia.index, copias_por_dia.values, width=1.5, color="#C44E52")
ax.set(title="Nº de clientes com o dia copiado de outro dia, por data", ylabel="clientes")
salvar("fig01_dias_copiados"); plt.show()
""")

md(r"""
Há milhares de cliente-dias copiados, concentrados no fim de 2014 (em **26/12/2014** quase todos os clientes repetem o dia 19/12). São valores **imputados pela fonte**, não medidos. Se ficarem, distorcem as análises: o Matrix Profile encontra um "motif" de distância zero que é só a cópia, e o ARIMA aprende uma repetição artificial. Na seção 4.5 eles viram `NaN` e são preenchidos de forma controlada.
""")

md("### 3.3 Regularidade do índice temporal")

code(r"""
passos = df_raw.index.to_series().diff().value_counts()
print("Intervalos entre registros consecutivos:")
print(passos.to_string())

idx_esperado = pd.date_range(df_raw.index.min(), df_raw.index.max(), freq="15min")
faltantes = idx_esperado.difference(df_raw.index)
print(f"\nRegistros esperados: {len(idx_esperado):,} | presentes: {len(df_raw):,} | faltando: {len(faltantes)}")
print("Índice monotônico crescente:", df_raw.index.is_monotonic_increasing)
""")

md("### 3.4 Zeros: clientes que entram depois e falhas de medição")

code(r"""
# Primeiro instante com consumo > 0 para cada cliente
primeiro_nz = df_raw.ne(0).idxmax()
frac_zeros = df_raw.eq(0).mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
primeiro_nz.dt.to_period("M").value_counts().sort_index().plot(kind="bar", ax=axes[0], color="#4C72B0", width=0.9)
axes[0].set(title="Mês da primeira medição > 0 por cliente", xlabel="", ylabel="nº de clientes")
axes[0].tick_params(axis="x", labelsize=7)
for i, lbl in enumerate(axes[0].get_xticklabels()):
    lbl.set_visible(i % 3 == 0)
sns.histplot(frac_zeros, bins=50, ax=axes[1], color="#C44E52")
axes[1].set(title="Fração de zeros por cliente (2011-2014)", xlabel="fração de registros = 0", ylabel="nº de clientes")
plt.tight_layout(); plt.show()

print(f"Clientes que só começam a medir a partir de 01/01/2012: {(primeiro_nz >= '2012-01-01').sum()}")
print(f"Clientes com mais de 50% de zeros: {(frac_zeros > 0.5).sum()}")
""")

md(r"""
A entrada dos clientes acontece em duas levas: cerca de 160 já medem em **janeiro/2011** e outros ~160 só começam em **janeiro/2012**; o restante entra aos poucos até 2014. Os zeros anteriores à entrada não são consumo zero: são **dados ausentes** e precisam virar `NaN`. Por isso o recorte de análise começa em 2012.
""")

md("### 3.5 Incoerências do horário de verão")

code(r"""
def ultimo_domingo(ano: int, mes: int) -> pd.Timestamp:
    # Em Portugal o horário de verão muda no último domingo de março e de outubro.
    fim_mes = pd.Timestamp(ano, mes, 1) + pd.offsets.MonthEnd(0)
    return fim_mes - pd.Timedelta(days=(fim_mes.weekday() + 1) % 7)


dias_marco = [ultimo_domingo(a, 3) for a in range(2011, 2015)]
dias_outubro = [ultimo_domingo(a, 10) for a in range(2011, 2015)]

# Consumo total da rede (soma dos clientes) nas primeiras horas desses dias
total = df_raw.sum(axis=1)
fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for dia in dias_marco:
    trecho = total[dia: dia + pd.Timedelta(hours=4)]
    axes[0].plot(trecho.index.hour + trecho.index.minute / 60, trecho.values, marker="o", ms=3, label=dia.date())
for dia in dias_outubro:
    trecho = total[dia: dia + pd.Timedelta(hours=4)]
    axes[1].plot(trecho.index.hour + trecho.index.minute / 60, trecho.values, marker="o", ms=3, label=dia.date())
axes[0].set(title="Último domingo de março: buraco entre 1h e 2h", xlabel="hora", ylabel="consumo total (kW)")
axes[1].set(title="Último domingo de outubro: pico entre 1h e 2h", xlabel="hora")
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout(); salvar("fig02_horario_verao"); plt.show()
""")

md(r"""
O gráfico confirma a nota da documentação: em março a rede inteira vai a zero entre 1h e 2h (hora que não existiu) e em outubro aparece um pico nesse intervalo (duas horas somadas). As duas coisas são **artefatos do relógio**, não comportamento de consumo. Se ficarem na série, o Matrix Profile vai apontá-las como anomalias e o ARIMA vai tratá-las como choques. São corrigidas na seção 4.4.
""")

md("### 3.6 Padrões temporais: tendência e sazonalidade")

code(r"""
# Consumo total diário da rede em kWh (kW/4 por intervalo de 15 min)
total_diario = (df_raw.sum(axis=1) / 4).resample("D").sum() / 1e6

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(total_diario, lw=0.8, color="#4C72B0", label="diário")
ax.plot(total_diario.rolling(30, center=True).mean(), lw=2, color="#C44E52", label="média móvel 30 dias")
ax.set(title="Consumo total diário da rede", ylabel="GWh/dia")
ax.legend(); salvar("fig03_total_diario"); plt.show()
""")

code(r"""
# Perfil médio hora x dia da semana (2012-2014, todos os clientes)
recorte = df_raw.loc["2012":"2014"].sum(axis=1)
perfil = recorte.groupby([recorte.index.dayofweek, recorte.index.hour]).mean().unstack() / 1e3
perfil.index = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]

fig, ax = plt.subplots(figsize=(14, 3.5))
sns.heatmap(perfil, cmap="viridis", ax=ax, cbar_kws={"label": "MW médio"})
ax.set(title="Consumo médio da rede por dia da semana e hora", xlabel="hora do dia", ylabel="")
salvar("fig04_perfil_hora_semana"); plt.show()
""")

code(r"""
# Uma semana de alguns clientes na resolução original (15 min)
amostra = ["MT_002", "MT_124", "MT_250", "MT_362"]
semana = df_raw.loc["2013-03-04":"2013-03-10", amostra]
fig, axes = plt.subplots(len(amostra), 1, figsize=(14, 7), sharex=True)
for ax, c in zip(axes, amostra):
    ax.plot(semana[c], lw=0.9)
    ax.set_ylabel(c, rotation=0, labelpad=25)
axes[0].set_title("Uma semana (04-10/03/2013) em resolução de 15 min")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d/%m"))
plt.tight_layout(); plt.show()
""")

md(r"""
**Resumo da EDA**

- Sazonalidade **diária** forte (vale de madrugada, picos de manhã e à noite) e **semanal** (consumo menor no domingo).
- Sazonalidade **anual**: inverno com consumo maior; queda visível nas festas de fim de ano.
- **Tendência**: o total da rede sobe ao longo de 2011, mas esse salto é o efeito da entrada de novos clientes, não de mais consumo. Isso reforça usar 2012-2014.
- Clientes diferem tanto na **escala** quanto no **formato** do perfil (comercial, residencial, turno noturno), o que motiva o agrupamento.
""")

# =============================================================================
# 4. Pré-processamento
# =============================================================================
md(r"""
## 4. Pré-processamento

Cada passo fica numa função pequena para ser fácil auditar o que foi alterado. A ordem importa:

1. Ordenar o índice e remover timestamps duplicados.
2. Ajustar a convenção do timestamp e converter kW → kWh.
3. Garantir a grade regular de 15 min.
4. Corrigir as incoerências do horário de verão.
5. Descartar dias copiados pela fonte.
6. Transformar zeros que representam ausência em `NaN`.
7. Interpolar lacunas curtas e agregar para frequência horária e diária.
8. Recortar o período, selecionar clientes e preencher lacunas longas com o padrão semanal.
9. Normalizar (Z-score global e Z-score com janela móvel).
""")

md("### 4.1 Ordenação e duplicatas")

code(r"""
def remover_duplicatas(df: pd.DataFrame) -> pd.DataFrame:
    # Mantém a primeira ocorrência de cada timestamp e garante ordem cronológica.
    antes = len(df)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    print(f"Timestamps duplicados removidos: {antes - len(df)}")
    return df


df = remover_duplicatas(df_raw.copy())
""")

md(r"""
### 4.2 Convenção do timestamp e unidade

O timestamp marca o **fim** do intervalo (`00:15` = consumo de 00:00 a 00:15). Deslocamos 15 min para trás para que marque o **início**: assim, ao agregar por hora ou dia, o intervalo 23:45–00:00 fica no dia certo. Também convertemos potência média (kW) em energia (kWh = kW × 0,25 h), que pode ser somada na agregação.
""")

code(r"""
def ajustar_timestamp_e_unidade(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = df.index - pd.Timedelta(minutes=15)
    return df * 0.25


df = ajustar_timestamp_e_unidade(df)
print("Novo período:", df.index.min(), "->", df.index.max())
""")

md("### 4.3 Grade temporal regular (15 min)")

code(r"""
def regularizar_indice(df: pd.DataFrame, freq: str = "15min") -> pd.DataFrame:
    # Reindexa para a grade completa; instantes que faltarem viram NaN e serão interpolados depois.
    grade = pd.date_range(df.index.min(), df.index.max(), freq=freq)
    inseridos = len(grade.difference(df.index))
    df = df.reindex(grade)
    df.index.name = "timestamp"
    print(f"Instantes inseridos na grade: {inseridos} | frequência do índice: {df.index.freqstr}")
    return df


df = regularizar_indice(df)
""")

md(r"""
### 4.4 Horário de verão

- **Março (23 h)**: a hora das 1h às 2h vem zerada para todos → vira `NaN` e é preenchida (4.7).
- **Outubro (25 h)**: a hora das 1h às 2h soma duas horas → divide por 2.

Antes de corrigir, conferimos nos próprios dados quais instantes estão afetados.
""")

code(r"""
def instantes_hora_dst(dia: pd.Timestamp) -> pd.DatetimeIndex:
    # Intervalos de 15 min que começam entre 01:00 e 01:45 (já na convenção de início do intervalo).
    return pd.date_range(dia + pd.Timedelta(hours=1), periods=4, freq="15min")


def razao_hora_dst(df: pd.DataFrame, dia: pd.Timestamp) -> float:
    # Consumo total da rede entre 1h e 2h dividido pela média da hora anterior e da posterior.
    # ~1 = normal; ~0 = hora inexistente (março); ~2 = duas horas somadas (outubro).
    tot = df.sum(axis=1)
    h = tot.loc[instantes_hora_dst(dia)].sum()
    vizinhas = (tot.loc[instantes_hora_dst(dia - pd.Timedelta(hours=1))].sum()
                + tot.loc[instantes_hora_dst(dia + pd.Timedelta(hours=1))].sum()) / 2
    return h / vizinhas


# Conferência antes da correção
for dia_m, dia_o in zip(dias_marco, dias_outubro):
    print(f"março {dia_m.date()}: razão = {razao_hora_dst(df, dia_m):.2f} | "
          f"outubro {dia_o.date()}: razão = {razao_hora_dst(df, dia_o):.2f}")


def corrigir_horario_verao(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for dia in dias_marco:
        df.loc[instantes_hora_dst(dia)] = np.nan
    for dia in dias_outubro:
        df.loc[instantes_hora_dst(dia)] = df.loc[instantes_hora_dst(dia)] / 2
    return df


df = corrigir_horario_verao(df)
""")

md(r"""
### 4.5 Dias copiados (duplicatas internas)

Os cliente-dias idênticos ao dia anterior ou ao mesmo dia da semana anterior (seção 3.2) viram `NaN`. Mantemos o dia original e descartamos a cópia, que é sempre a data posterior.
""")

code(r"""
def remover_dias_copiados(df: pd.DataFrame) -> pd.DataFrame:
    assert df.index[0] == df.index[0].normalize() and len(df) % 96 == 0, "df precisa começar à meia-noite"
    copiado = detectar_dias_copiados(df)
    mascara = np.repeat(copiado, 96, axis=0)        # expande dia -> 96 registros de 15 min
    print(f"Cliente-dias copiados -> NaN: {copiado.sum():,} ({mascara.sum():,} registros)")
    return df.mask(mascara)


df = remover_dias_copiados(df)
""")

md(r"""
### 4.6 Zeros que significam ausência

Dois casos:

1. **Antes da entrada do cliente**: todo zero anterior à primeira medição positiva vira `NaN`.
2. **Falha de medição**: sequências de zeros com **1 dia ou mais** (`MIN_ZEROS_FALHA` = 96 registros). Nenhum cliente ativo consome exatamente 0 kWh por 24 h seguidas; isso é medidor parado ou cliente desligado. Zeros curtos (alguns minutos) são mantidos porque podem ser reais.

Também checamos valores negativos, que não fazem sentido físico para consumo.
""")

code(r"""
def mascara_sequencias_zero(x: np.ndarray, min_len: int) -> np.ndarray:
    # Retorna True nas posições que pertencem a sequências de zeros com tamanho >= min_len.
    eh_zero = np.r_[0, (x == 0).astype(np.int8), 0]
    borda = np.diff(eh_zero)
    inicios, fins = np.where(borda == 1)[0], np.where(borda == -1)[0]
    mascara = np.zeros(len(x), dtype=bool)
    for i, f in zip(inicios, fins):
        if f - i >= min_len:
            mascara[i:f] = True
    return mascara


def tratar_zeros(df: pd.DataFrame, min_len: int) -> pd.DataFrame:
    df = df.copy()
    n_neg = int((df < 0).sum().sum())
    df = df.mask(df < 0)

    # (1) zeros antes da primeira medição positiva
    ativo = df.gt(0).cummax()
    n_inicio = int((~ativo & df.eq(0)).sum().sum())
    df = df.where(ativo)

    # (2) sequências longas de zeros = falha de medição
    n_falha = 0
    for c in df.columns:
        m = mascara_sequencias_zero(df[c].to_numpy(), min_len)
        n_falha += int(m.sum())
        df.loc[m, c] = np.nan

    print(f"Valores negativos -> NaN:             {n_neg:,}")
    print(f"Zeros antes da entrada -> NaN:        {n_inicio:,}")
    print(f"Zeros em falhas (>= {min_len} reg.) -> NaN: {n_falha:,}")
    return df


df = tratar_zeros(df, MIN_ZEROS_FALHA)
print(f"\nFração de NaN na base após o tratamento: {df.isna().mean().mean():.1%}")
""")

md(r"""
### 4.7 Interpolação de lacunas curtas e agregação

- **Interpolação temporal** só para lacunas de até 2 h (`LIMITE_INTERP_15MIN` = 8 registros) e apenas **entre** valores válidos (`limit_area="inside"`). Lacunas maiores continuam `NaN`; inventar dias inteiros de consumo distorceria o agrupamento e o ARIMA.
- **Agregação horária** por soma de energia (kWh/h), exigindo os 4 registros da hora (`min_count=4`). É a resolução usada no Matrix Profile.
- **Agregação diária** (kWh/dia), exigindo as 24 horas. É a resolução do agrupamento e do ARIMA: reduz o ruído e deixa as séries curtas o suficiente para calcular DTW entre centenas de clientes.
""")

code(r"""
def interpolar_lacunas_curtas(df: pd.DataFrame, limite: int) -> pd.DataFrame:
    antes = int(df.isna().sum().sum())
    df = df.interpolate(method="time", limit=limite, limit_area="inside")
    print(f"Valores interpolados: {antes - int(df.isna().sum().sum()):,}")
    return df


def agregar(df: pd.DataFrame, freq: str, min_count: int) -> pd.DataFrame:
    return df.resample(freq).sum(min_count=min_count)


df = interpolar_lacunas_curtas(df, LIMITE_INTERP_15MIN)
df_h = agregar(df, "h", min_count=4)
df_d = agregar(df_h, "D", min_count=24)
print(f"Horária: {df_h.shape} ({df_h.index.freqstr}) | Diária: {df_d.shape} ({df_d.index.freqstr})")
""")

md("### 4.8 Recorte do período e seleção de clientes")

code(r"""
def selecionar_clientes(df: pd.DataFrame, inicio: str, fim: str, max_frac: float) -> list:
    # Mantém clientes com no máximo `max_frac` de lacunas dentro do período de análise.
    frac = df.loc[inicio:fim].isna().mean()
    return frac[frac <= max_frac].index.tolist(), frac


clientes, frac_ausente = selecionar_clientes(df_d, PERIODO_INICIO, PERIODO_FIM, MAX_FRAC_AUSENTE)
print(f"Clientes selecionados: {len(clientes)} de {df_d.shape[1]}")
print(f"Descartados: {df_d.shape[1] - len(clientes)} "
      f"(entraram depois de {PERIODO_INICIO}, saíram antes de {PERIODO_FIM} ou têm falhas longas)")

df_h_sel = df_h.loc[PERIODO_INICIO:PERIODO_FIM, clientes]
df_d_sel = df_d.loc[PERIODO_INICIO:PERIODO_FIM, clientes]

def preencher_sazonal(df: pd.DataFrame, periodo: int = 168, max_iter: int = 10) -> pd.DataFrame:
    # Preenche lacunas longas com a média da mesma hora em até 2 semanas antes e 2 depois.
    # Uma reta ligando dois dias distantes apagaria o ciclo diário; a média sazonal o preserva.
    # Usar 4 vizinhos evita que, na borda da série, o preenchimento vire cópia de um único dia.
    df = df.copy()
    n_inicial = int(df.isna().sum().sum())
    for _ in range(max_iter):              # repete para lacunas maiores que duas semanas
        if not df.isna().any().any():
            break
        vizinhos = np.stack([df.shift(s).to_numpy() for s in (periodo, -periodo, 2 * periodo, -2 * periodo)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)   # "mean of empty slice"
            estimativa = np.nanmean(vizinhos, axis=0)
        df = df.fillna(pd.DataFrame(estimativa, index=df.index, columns=df.columns))
    df = df.interpolate(method="time", limit_direction="both")   # sobra residual nas bordas
    print(f"Valores horários preenchidos: {n_inicial:,}")
    return df


# Lacunas residuais (<= 1% do período) dos clientes mantidos.
# Guardamos onde houve preenchimento: o Matrix Profile (Etapa 2) deve usar só dados medidos.
preenchido_h = df_h_sel.isna()
df_h_sel = preencher_sazonal(df_h_sel)
df_d_sel = df_h_sel.resample("D").sum()

# Clientes com consumo constante não têm formato a comparar (desvio zero quebra a normalização Z)
constantes = df_d_sel.columns[df_d_sel.std() == 0]
df_d_sel = df_d_sel.drop(columns=constantes)
df_h_sel = df_h_sel.drop(columns=constantes)
clientes = df_d_sel.columns.tolist()

assert df_d_sel.isna().sum().sum() == 0 and df_h_sel.isna().sum().sum() == 0
assert df_d_sel.index.freqstr == "D" and df_h_sel.index.freqstr == "h"
print(f"Base final diária: {df_d_sel.shape}, horária: {df_h_sel.shape}, sem NaN e com frequência regular.")
""")

code(r"""
# Salva a base tratada para reuso (relatório, outros notebooks)
df_d_sel.to_csv(DIR_PROC / "consumo_diario_kwh.csv.gz")
df_h_sel.to_pickle(DIR_PROC / "consumo_horario_kwh.pkl")

resumo_tratamento = pd.DataFrame({
    "etapa": ["Base bruta", "Após recorte 2012-2014 e seleção", "Série diária final", "Série horária final"],
    "linhas": [len(df_raw), len(df_d_sel), len(df_d_sel), len(df_h_sel)],
    "clientes": [df_raw.shape[1], len(clientes), len(clientes), len(clientes)],
    "frequência": ["15 min", "diária", "diária", "horária"],
})
resumo_tratamento
""")

md(r"""
### 4.9 Normalização Z (global e com janela)

Duas variantes, usadas em lugares diferentes:

**Z-score global** (por série):  $\;z_t = \dfrac{x_t - \bar{x}}{s_x}$

Remove nível e escala de cada cliente e preserva o **formato** da curva. É a entrada do DTW na Etapa 1: queremos agrupar clientes pelo padrão (semanal, anual), não pelo tamanho.

**Z-score com janela móvel** (largura $w$):  $\;z_t = \dfrac{x_t - \bar{x}_{t,w}}{s_{t,w}}$

Média e desvio são calculados numa janela que anda junto com a série. Isso remove tendência e mudanças lentas de nível, deixando só a variação local. É exatamente o que o Matrix Profile faz internamente com cada subsequência de tamanho $m$ (Etapa 2). Por isso uma mudança só de escala não gera falsa anomalia lá.
""")

code(r"""
def znormalize(x, eps: float = 1e-8):
    # Z-score global: média 0 e desvio 1 na série inteira.
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + eps)


def znormalize_janela(serie: pd.Series, janela: int, eps: float = 1e-8) -> pd.Series:
    # Z-score local com janela móvel centrada; bordas usam janelas parciais.
    media = serie.rolling(janela, center=True, min_periods=janela // 2).mean()
    desvio = serie.rolling(janela, center=True, min_periods=janela // 2).std()
    return (serie - media) / (desvio + eps)


exemplo = df_d_sel[clientes[0]]
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
axes[0].plot(exemplo, lw=0.8); axes[0].set_title(f"{clientes[0]}: série diária original (kWh/dia)")
axes[1].plot(exemplo.index, znormalize(exemplo), lw=0.8, color="#55A868")
axes[1].set_title("Z-score global: mesmo formato, escala padronizada (tendência e sazonalidade anual preservadas)")
axes[2].plot(znormalize_janela(exemplo, JANELA_ZNORM), lw=0.8, color="#C44E52")
axes[2].set_title(f"Z-score com janela de {JANELA_ZNORM} dias: tendência e sazonalidade anual removidas, sobra a variação local")
plt.tight_layout(); salvar("fig05_normalizacao_z"); plt.show()
""")

# =============================================================================
# 5. Etapa 1
# =============================================================================
md(r"""
## 5. Etapa 1: Agrupamento hierárquico AGNES com DTW

**Entrada:** séries diárias (2012-2014, 1.096 dias) de cada cliente, com Z-score global.

**Distância DTW (Dynamic Time Warping):** alinha as duas séries permitindo pequenos deslocamentos no tempo antes de medir a diferença. Dois clientes com o mesmo padrão, mas com picos defasados em alguns dias (férias em semanas diferentes, feriados móveis), ficam próximos no DTW e distantes na Euclidiana. A banda de **Sakoe-Chiba** limita o deslocamento a `RAIO_DTW` = 7 dias: evita alinhamentos absurdos (casar janeiro com julho) e reduz o custo de $O(n^2)$ para $O(n \cdot r)$.

**AGNES (AGglomerative NESting):** começa com cada série num grupo e une, a cada passo, os dois grupos mais próximos, até sobrar um só. O critério de ligação define "proximidade entre grupos":
- **average (UPGMA)**: média das distâncias entre todos os pares. Funciona com qualquer matriz de distâncias, inclusive DTW.
- **ward**: une o par que menos aumenta a variância interna. É derivado para distância **Euclidiana**; com DTW o `scipy` calcula, mas como aproximação. Rodamos os dois e comparamos.
""")

code(r"""
X = np.vstack([znormalize(df_d_sel[c].to_numpy()) for c in clientes])
print(f"Matriz de séries: {X.shape[0]} clientes x {X.shape[1]} dias")

t0 = time.time()
D_dtw = cdist_dtw(X, global_constraint="sakoe_chiba", sakoe_chiba_radius=RAIO_DTW, n_jobs=-1)
D_dtw = (D_dtw + D_dtw.T) / 2            # garante simetria numérica
np.fill_diagonal(D_dtw, 0)
print(f"Matriz DTW {D_dtw.shape} calculada em {time.time() - t0:.1f} s")
np.save(DIR_PROC / "matriz_dtw.npy", D_dtw)
""")

code(r"""
D_cond = squareform(D_dtw, checks=False)   # formato condensado exigido pelo linkage

ligacoes = {}
for metodo in ["average", "ward"]:
    Z = linkage(D_cond, method=metodo)
    coef_cofenetico, _ = cophenet(Z, D_cond)
    ligacoes[metodo] = Z
    print(f"{metodo:8s} | correlação cofenética = {coef_cofenetico:.3f}")
""")

md(r"""
A **correlação cofenética** mede quanto o dendrograma preserva as distâncias DTW originais (1 = perfeito). Ela mostra qual ligação representa melhor a matriz, mas não define o número de grupos. Isso fica com a silhueta.
""")

md("### 5.1 Dendrogramas")

code(r"""
fig, axes = plt.subplots(2, 1, figsize=(16, 10))
for ax, (metodo, Z) in zip(axes, ligacoes.items()):
    dendrogram(Z, ax=ax, no_labels=True, color_threshold=0.7 * Z[:, 2].max(), above_threshold_color="#999999")
    ax.set(title=f"Dendrograma AGNES ({metodo}) com distância DTW: {len(clientes)} clientes",
           ylabel="distância de fusão")
plt.tight_layout(); salvar("fig06_dendrogramas"); plt.show()
""")

md(r"""
### 5.2 Coeficiente de silhueta para vários *k*

Para cada série $i$ no grupo $A$:

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}$$

- $a(i)$: distância DTW média de $i$ aos outros membros de $A$ (coesão);
- $b(i)$: menor distância média de $i$ a outro grupo (separação).

$s(i) \approx 1$: série bem encaixada; $s(i) \approx 0$: série na fronteira entre dois grupos; $s(i) < 0$: série mais parecida com outro grupo do que com o seu (mal alocada ou ruído). O coeficiente do agrupamento é a média dos $s(i)$.

Cortamos o dendrograma em cada $k$ de 2 a 10 com `fcluster(..., criterion="maxclust")` e calculamos a silhueta **sobre a própria matriz DTW** (`metric="precomputed"`).
""")

code(r"""
linhas = []
rotulos = {}
for metodo, Z in ligacoes.items():
    for k in FAIXA_K:
        rot = fcluster(Z, t=k, criterion="maxclust")
        s = silhouette_samples(D_dtw, rot, metric="precomputed")
        rotulos[(metodo, k)] = rot
        tamanhos = np.bincount(rot)[1:]
        linhas.append({
            "ligação": metodo, "k": k, "silhueta média": s.mean(),
            "nº s(i) < 0": int((s < 0).sum()), "% s(i) < 0": (s < 0).mean() * 100,
            "menor grupo": int(tamanhos.min()), "maior grupo": int(tamanhos.max()),
        })
tabela_sil = pd.DataFrame(linhas)

fig, ax = plt.subplots(figsize=(10, 4))
for metodo, cor in [("average", "#4C72B0"), ("ward", "#C44E52")]:
    t = tabela_sil[tabela_sil["ligação"] == metodo]
    ax.plot(t["k"], t["silhueta média"], marker="o", lw=2, color=cor, label=metodo)
ax.set(title="Silhueta média por número de grupos", xlabel="k", ylabel="silhueta média", xticks=list(FAIXA_K))
ax.legend(); salvar("fig07_silhueta_por_k"); plt.show()

tabela_sil.round(3)
""")

code(r"""
# Escolha objetiva: maior silhueta média, exigindo grupos com pelo menos 3 séries
# (um "grupo" de 1 ou 2 clientes isolados é outlier, não um perfil de consumo).
candidatos = tabela_sil[tabela_sil["menor grupo"] >= 3]
melhor = candidatos.loc[candidatos["silhueta média"].idxmax()]
METODO, K = melhor["ligação"], int(melhor["k"])
print(f"Escolha: ligação = {METODO}, k = {K}, silhueta média = {melhor['silhueta média']:.3f}, "
      f"{int(melhor['nº s(i) < 0'])} séries com s(i) < 0")
""")

md("### 5.3 Gráficos de silhueta detalhados")

code(r"""
def grafico_silhueta(ax, D, rot, titulo):
    s = silhouette_samples(D, rot, metric="precomputed")
    media = s.mean()
    paleta = sns.color_palette("tab10", n_colors=rot.max())
    y = 0
    for g in range(1, rot.max() + 1):
        sg = np.sort(s[rot == g])
        ax.fill_betweenx(np.arange(y, y + len(sg)), 0, sg, color=paleta[g - 1], alpha=0.85, lw=0)
        ax.text(-0.02, y + len(sg) / 2, str(g), ha="right", va="center", fontsize=8)
        y += len(sg) + 4
    ax.axvline(media, color="red", ls="--", lw=1.2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"{titulo}\nmédia = {media:.3f} | s<0: {(s < 0).sum()}", fontsize=10)
    ax.set_yticks([]); ax.set_xlim(-0.4, 1)


ks_plot = [k for k in FAIXA_K if k <= 7]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, k in zip(axes.ravel(), ks_plot):
    grafico_silhueta(ax, D_dtw, rotulos[(METODO, k)], f"{METODO}, k = {k}")
plt.suptitle("Gráficos de silhueta detalhados (cada faixa colorida é um grupo; linha vermelha = média)", y=1.0)
plt.tight_layout(); salvar("fig08_silhueta_detalhada"); plt.show()
""")

code(r"""
# Séries com silhueta negativa no k escolhido: candidatas a ruído ou alocação ambígua
rot_final = rotulos[(METODO, K)]
s_final = silhouette_samples(D_dtw, rot_final, metric="precomputed")
negativos = pd.DataFrame({"cliente": clientes, "grupo": rot_final, "silhueta": s_final})
negativos = negativos[negativos["silhueta"] < 0].sort_values("silhueta")
print(f"{len(negativos)} séries com s(i) < 0 em {METODO}, k={K}:")
negativos.head(15)
""")

md("### 5.4 Corte do dendrograma no *k* escolhido")

code(r"""
Z = ligacoes[METODO]
# Altura de corte entre a fusão que leva a K grupos e a que leva a K-1 grupos
altura_corte = (Z[-K, 2] + Z[-(K - 1), 2]) / 2

fig, ax = plt.subplots(figsize=(16, 6))
dendrogram(Z, ax=ax, no_labels=True, color_threshold=altura_corte, above_threshold_color="#999999")
ax.axhline(altura_corte, color="red", ls="--", lw=1.5, label=f"corte em {altura_corte:.1f} -> k = {K}")
ax.set(title=f"Dendrograma AGNES ({METODO}) cortado pela silhueta", ylabel="distância de fusão")
ax.legend(); salvar("fig09_dendrograma_corte"); plt.show()
""")

code(r"""
# Perfil de cada grupo: série média (z-score) e padrão semanal médio
grupos = pd.Series(rot_final, index=clientes, name="grupo")
paleta = sns.color_palette("tab10", n_colors=K)
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5), gridspec_kw={"width_ratios": [3, 1]})
dias_semana = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
for g in range(1, K + 1):
    membros = grupos[grupos == g].index
    media_g = pd.Series(X[rot_final == g].mean(axis=0), index=df_d_sel.index)
    axes[0].plot(media_g.rolling(7, center=True).mean(), color=paleta[g - 1], lw=1.5,
                 label=f"grupo {g} (n={len(membros)})")
    semanal = media_g.groupby(media_g.index.dayofweek).mean()
    axes[1].plot(dias_semana, semanal.values, marker="o", color=paleta[g - 1])
axes[0].set(title="Série média de cada grupo (z-score, média móvel de 7 dias)", ylabel="z")
axes[1].set(title="Perfil semanal médio", ylabel="z")
axes[0].legend(fontsize=8, ncol=2)
plt.tight_layout(); salvar("fig10_perfis_grupos"); plt.show()

grupos.value_counts().sort_index().to_frame("nº de clientes").T
""")

md(r"""
**Leitura dos grupos (ward, k = 2):**

- **Grupo 1 (maior):** consumo alto no **verão** (pico em julho/agosto) e pico semanal no **sábado**. É o perfil de comércio, restauração e turismo, que cresce nas férias e nos fins de semana.
- **Grupo 2:** consumo alto no **inverno** e queda forte no **domingo**, com dias úteis estáveis. É o perfil de serviços e escritórios, com aquecimento elétrico no frio e fechamento no fim de semana.

Os dois grupos são quase **espelhados** ao longo do ano, e por isso o corte em dois grupos tem a maior silhueta: a diferença entre "pico de verão" e "pico de inverno" domina a distância DTW entre séries anuais. Com k = 3 o terceiro grupo é pequeno e tem várias silhuetas negativas (gráfico 5.3), ou seja, não forma um perfil coeso.
""")

md(r"""
### 5.5 Como a silhueta define o ponto de corte do dendrograma

O dendrograma mostra **todas** as partições possíveis, de *n* grupos até 1, mas não diz onde cortar. Escolher "o maior salto vertical" a olho é subjetivo e depende da escala do gráfico.

A silhueta transforma essa escolha num critério numérico:

1. **Cada altura de corte equivale a um *k***. Cortar o dendrograma numa altura *h* gera um número de grupos; percorrer *k* = 2…10 é percorrer as alturas de corte possíveis.
2. **Para cada *k* calculamos coesão e separação reais**, sobre a matriz DTW original e não sobre as alturas do dendrograma. A silhueta média resume o quanto os grupos daquele corte são compactos e afastados entre si.
3. **O corte escolhido é o *k* de maior silhueta média**, com uma restrição de bom senso: grupos de 1–2 séries são outliers isolados, não perfis, e inflam artificialmente a silhueta.
4. **O gráfico detalhado mostra o que a média esconde**:
   - faixas que não chegam à linha vermelha indicam grupos fracos;
   - faixas muito desiguais indicam um grupo que engoliu os outros;
   - barras **negativas** indicam séries mais próximas de outro grupo do que do próprio: alocação ambígua ou ruído. Se um *k* maior zera os negativos sem derrubar a média, ele é preferível.

Na prática: a curva de silhueta aponta o candidato, o gráfico detalhado valida esse candidato, e a linha vermelha no dendrograma (5.4) mostra a altura correspondente.
""")

# =============================================================================
# 6. Etapa 2
# =============================================================================
md(r"""
## 6. Etapa 2: Matrix Profile (motifs e discords)

### 6.1 Escolha da série representativa

Usamos o **medoide** do maior grupo da Etapa 1: o cliente com a menor soma de distâncias DTW aos demais membros do grupo. É uma série real (não uma média sintética) e é a que melhor representa o padrão mais comum na base.

O Matrix Profile é calculado na série **horária** de um ano (8.760 pontos): a resolução diária esconderia o ciclo dia/noite, que é o padrão repetitivo mais forte.
""")

code(r"""
maior_grupo = grupos.value_counts().idxmax()
membros = np.where(rot_final == maior_grupo)[0]
sub = D_dtw[np.ix_(membros, membros)]
REPRESENTANTE = clientes[membros[sub.sum(axis=1).argmin()]]
print(f"Maior grupo: {maior_grupo} ({len(membros)} clientes) -> medoide: {REPRESENTANTE}")

serie_h = df_h_sel.loc[ANO_MP, REPRESENTANTE]
T_completo = serie_h.to_numpy(dtype=np.float64)

# Horas preenchidas no pré-processamento voltam a ser NaN: o stumpy ignora (distância infinita)
# subsequências com NaN, então motifs e discords vêm só de dados realmente medidos.
T = T_completo.copy()
T[preenchido_h.loc[ANO_MP, REPRESENTANTE].to_numpy()] = np.nan
print(f"Série horária {ANO_MP}: {len(T)} pontos | horas preenchidas mascaradas no MP: {int(np.isnan(T).sum())}")

fig, ax = plt.subplots(figsize=(14, 3.5))
ax.plot(serie_h, lw=0.5)
ax.set(title=f"{REPRESENTANTE}: consumo horário em {ANO_MP}", ylabel="kWh")
plt.show()
""")

md(r"""
### 6.2 Janela de subsequência *m*

O tamanho *m* precisa casar com a periodicidade da série: muito curto e o motif é um pedaço sem sentido; muito longo e o padrão se dilui. A ACF da série horária mostra onde a série se repete.
""")

code(r"""
acf_h = acf(T_completo, nlags=24 * 8, fft=True)
picos = [lag for lag in range(2, len(acf_h) - 1) if acf_h[lag] > acf_h[lag - 1] and acf_h[lag] > acf_h[lag + 1]]
picos_top = sorted(picos, key=lambda l: acf_h[l], reverse=True)[:5]

fig, ax = plt.subplots(figsize=(14, 3.5))
ax.bar(range(len(acf_h)), acf_h, width=0.8, color="#4C72B0")
for lag in [24, 168]:
    ax.axvline(lag, color="red", ls="--", lw=1)
    ax.text(lag + 1, 0.9, f"lag {lag}", color="red")
ax.set(title="ACF da série horária", xlabel="defasagem (horas)", ylabel="autocorrelação", ylim=(-0.3, 1))
salvar("fig11_acf_horaria"); plt.show()
print("Picos locais mais altos da ACF (lag: valor):", {l: round(acf_h[l], 3) for l in picos_top})
""")

code(r"""
m = 24   # um dia: o ciclo dominante identificado na ACF
t0 = time.time()
mp = stumpy.stump(T, m)                       # Z-normaliza cada subsequência internamente
P = mp[:, 0].astype(float)                    # distância ao vizinho mais próximo
P[~np.isfinite(P)] = np.nan                   # subsequências com hora mascarada ficam de fora
I = mp[:, 1].astype(int)                      # índice do vizinho mais próximo
inicio_sub = serie_h.index[: len(P)]
print(f"Matrix Profile com m = {m}: {len(P)} subsequências em {time.time() - t0:.1f} s")
""")

md(r"""
A ACF tem picos em **24, 48, 72… horas**, todos acima de 0,9 e caindo devagar: a série repete o mesmo desenho a cada dia. Escolhemos **m = 24**: a subsequência cobre exatamente um ciclo diário completo, a unidade natural de repetição do consumo. Uma janela de 168 h (semana) só valeria a pena se a ACF destacasse o lag 168 acima dos lags diários, o que não acontece aqui; além disso, daria apenas ~52 ciclos no ano para comparar.
""")

md("### 6.3 Motif: o par de subsequências mais parecido")

code(r"""
idx_motif = int(np.nanargmin(P))
idx_vizinho = int(I[idx_motif])
print(f"Motif: {inicio_sub[idx_motif]:%a %d/%m/%Y %H:%M}  <->  {inicio_sub[idx_vizinho]:%a %d/%m/%Y %H:%M}"
      f"  |  distância z-normalizada = {P[idx_motif]:.3f}")


def plot_mp_destaque(indices, cores, titulo, nome=None):
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(serie_h.index, T, lw=0.4, color="#999999")
    for i, cor in zip(indices, cores):
        axes[0].plot(serie_h.index[i: i + m], T[i: i + m], lw=2, color=cor)
        axes[1].axvline(inicio_sub[i], color=cor, ls="--", lw=1.2)
    axes[1].plot(inicio_sub, P, lw=0.6, color="#4C72B0")
    axes[0].set(title=titulo, ylabel="kWh")
    axes[1].set(ylabel="Matrix Profile")
    plt.tight_layout(); salvar(nome); plt.show()


def plot_sobreposicao(indices, cores, rotulos_leg, titulo, nome=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.5))
    for i, cor, r in zip(indices, cores, rotulos_leg):
        axes[0].plot(range(m), T[i: i + m], marker="o", ms=3, color=cor, label=r)
        axes[1].plot(range(m), znormalize(T[i: i + m]), marker="o", ms=3, color=cor, label=r)
    axes[0].set(title=f"{titulo}: valores originais", xlabel="hora dentro da janela", ylabel="kWh")
    axes[1].set(title=f"{titulo}: z-normalizadas (o que o MP compara)", xlabel="hora dentro da janela", ylabel="z")
    axes[0].legend(fontsize=8)
    plt.tight_layout(); salvar(nome); plt.show()


plot_mp_destaque([idx_motif, idx_vizinho], ["#C44E52", "#55A868"], f"Par motif (m = {m}) destacado na série", nome="fig12a_motif_serie")
plot_sobreposicao([idx_motif, idx_vizinho], ["#C44E52", "#55A868"],
                  [f"{inicio_sub[idx_motif]:%a %d/%m %Hh}", f"{inicio_sub[idx_vizinho]:%a %d/%m %Hh}"],
                  "Motif", nome="fig12b_motif_sobreposicao")
""")

md("### 6.4 Discord: a subsequência mais anômala")

code(r"""
P_finito = np.where(np.isnan(P), -np.inf, P)
idx_discord = int(np.argmax(P_finito))
idx_vizinho_d = int(I[idx_discord])
print(f"Discord: {inicio_sub[idx_discord]:%a %d/%m/%Y %H:%M} | distância ao vizinho mais próximo = {P[idx_discord]:.3f}")
print(f"Vizinho mais próximo do discord: {inicio_sub[idx_vizinho_d]:%a %d/%m/%Y %H:%M}")

# Top-5 discords sem sobreposição (zona de exclusão de m pontos), para contexto
P_tmp, top_discords = P_finito.copy(), []
for _ in range(5):
    i = int(np.argmax(P_tmp)); top_discords.append(i)
    P_tmp[max(0, i - m): i + m] = -np.inf
pd.DataFrame({"início": [inicio_sub[i] for i in top_discords],
              "dia da semana": [inicio_sub[i].day_name() for i in top_discords],
              "distância MP": [P[i] for i in top_discords]}).round(3)
""")

code(r"""
plot_mp_destaque([idx_discord], ["#C44E52"], "Discord (maior valor do Matrix Profile)", nome="fig13a_discord_serie")
plot_sobreposicao([idx_discord, idx_vizinho_d], ["#C44E52", "#4C72B0"],
                  ["discord", "vizinho mais próximo"], "Discord", nome="fig13b_discord_sobreposicao")
""")

md(r"""
### 6.5 Papel da normalização Z na eliminação de falsos positivos

O `stumpy.stump` z-normaliza **cada subsequência** antes de calcular a distância: subtrai a média e divide pelo desvio daquela janela de *m* pontos (a normalização com janela da seção 4.9, com $w = m$). A comparação passa a ser só de **formato**.

Sem isso (distância Euclidiana pura, `stumpy.aamp`), um dia com o mesmo formato de sempre, mas consumo 50% maior por causa do frio, fica longe de todos os outros e vira "anomalia". É um **falso positivo**: o comportamento é normal, só a escala mudou.

Experimento controlado: pegamos um dia comum da série, multiplicamos por 1,8 (mesmo formato, outra escala) e comparamos os dois Matrix Profiles.
""")

code(r"""
# Dia "comum": o motif encontrado acima, alinhado ao início do dia
dia_teste = inicio_sub[idx_motif].normalize()
pos = serie_h.index.get_loc(dia_teste)
FATOR = 1.8
T_escala = T.copy()
T_escala[pos: pos + m] *= FATOR

def perfil_finito(mp_array):
    p = mp_array[:, 0].astype(float)
    p[~np.isfinite(p)] = np.nan
    return p


mp_z = perfil_finito(stumpy.stump(T_escala, m))      # com normalização Z
mp_raw = perfil_finito(stumpy.aamp(T_escala, m))     # sem normalização (Euclidiana)


def ranking(perfil, i):
    # Posição do índice i no ranking decrescente do Matrix Profile (1 = maior anomalia)
    return int(np.nansum(perfil > perfil[i])) + 1


print(f"Dia alterado: {dia_teste:%a %d/%m/%Y}, multiplicado por {FATOR}")
print(f"  MP z-normalizado: posição {ranking(mp_z, pos):>5} de {len(mp_z)} no ranking de anomalias")
print(f"  MP sem normalizar: posição {ranking(mp_raw, pos):>5} de {len(mp_raw)} no ranking de anomalias")

fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
axes[0].plot(serie_h.index, T_escala, lw=0.4, color="#999999")
axes[0].plot(serie_h.index[pos: pos + m], T_escala[pos: pos + m], color="#C44E52", lw=2,
             label=f"dia multiplicado por {FATOR}")
axes[0].legend(); axes[0].set(title="Série com uma alteração apenas de escala", ylabel="kWh")
axes[1].plot(inicio_sub, mp_z, lw=0.6, color="#4C72B0")
axes[1].axvline(dia_teste, color="#C44E52", ls="--")
axes[1].set(title="Matrix Profile z-normalizado (stumpy.stump): a janela do dia escalado é normal; "
                  "só as janelas que cruzam o degrau da meia-noite sobem", ylabel="distância")
axes[2].plot(inicio_sub, mp_raw, lw=0.6, color="#DD8452")
axes[2].axvline(dia_teste, color="#C44E52", ls="--")
axes[2].set(title="Matrix Profile sem normalização (stumpy.aamp): falso positivo de escala", ylabel="distância")
plt.tight_layout(); salvar("fig14_znorm_experimento"); plt.show()
""")

code(r"""
# Na série original (sem alteração), onde caem os discords de cada versão?
mp_raw_orig = perfil_finito(stumpy.aamp(T, m))
i_raw = int(np.nanargmax(mp_raw_orig))
nivel_medio = lambda i: np.nanmean(T[i: i + m])
print(f"Discord z-normalizado:   {inicio_sub[idx_discord]:%a %d/%m/%Y %Hh} | consumo médio da janela = "
      f"{nivel_medio(idx_discord):.1f} kWh/h")
print(f"Discord sem normalizar:  {inicio_sub[i_raw]:%a %d/%m/%Y %Hh} | consumo médio da janela = "
      f"{nivel_medio(i_raw):.1f} kWh/h")
print(f"Consumo médio horário do ano: {np.nanmean(T):.1f} kWh/h")
""")

md(r"""
**Leitura do experimento**

- **Sem normalização** (`aamp`), o dia multiplicado vira um dos maiores picos do perfil. Na série original, o discord "sem Z" é 24/12 às 13h, escolhido só porque o consumo daquela janela é baixo. Em ambos os casos o MP aponta **escala**, não comportamento: falsos positivos.
- **Com normalização Z** (`stump`), a janela que coincide com o dia escalado fica entre as **menos** anômalas do ano: o formato é idêntico ao de outros dias úteis. O que sobe são apenas as janelas que **cruzam a meia-noite**, onde a multiplicação criou um degrau artificial. O degrau é uma mudança real de formato, e o MP z-normalizado acerta ao apontá-lo.
- Os picos de 01/01 e da semana do Natal aparecem nos dois perfis, porque ali o **formato** do dia muda (sem a rampa de dia útil). São as anomalias verdadeiras.

Ou seja, a normalização Z por subsequência faz o MP responder a "o padrão é diferente?" e não a "o nível é diferente?". Numa base em que o nível varia com a estação (inverno × verão) e com o tamanho do cliente, essa é a pergunta certa.
""")

# =============================================================================
# 7. Etapa 3
# =============================================================================
md(r"""
## 7. Etapa 3: Modelagem preditiva ARIMA

Série: consumo **diário** (kWh/dia) do cliente representativo, 2012-2014. As últimas `H_TESTE` = 56 observações (8 semanas) ficam reservadas como teste e não entram em nenhuma decisão de modelagem (ACF, ADF, escolha de ordem).
""")

md("### 7.1 Série, tendência e sazonalidade")

code(r"""
y = df_d_sel[REPRESENTANTE].copy()
y.name = "kWh/dia"
y_treino, y_teste = y.iloc[:-H_TESTE], y.iloc[-H_TESTE:]
print(f"Treino: {y_treino.index.min():%d/%m/%Y} a {y_treino.index.max():%d/%m/%Y} ({len(y_treino)} dias)")
print(f"Teste:  {y_teste.index.min():%d/%m/%Y} a {y_teste.index.max():%d/%m/%Y} ({len(y_teste)} dias)")

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(y_treino, lw=0.7, label="treino")
ax.plot(y_teste, lw=0.7, color="#C44E52", label="teste")
ax.plot(y.rolling(30, center=True).mean(), lw=2, color="black", label="média móvel 30 dias")
ax.plot(y.rolling(30, center=True).std(), lw=1.2, ls="--", color="#8172B2", label="desvio móvel 30 dias")
ax.set(title=f"{REPRESENTANTE}: consumo diário", ylabel="kWh/dia")
ax.legend(ncol=4); plt.show()
""")

code(r"""
stl = STL(y_treino, period=SAZONALIDADE, robust=True).fit()
fig = stl.plot()
fig.set_size_inches(14, 8)
fig.suptitle("Decomposição STL (período semanal)", y=1.01)
plt.tight_layout(); salvar("fig15_stl"); plt.show()

forca_saz = max(0, 1 - stl.resid.var() / (stl.seasonal + stl.resid).var())
forca_tend = max(0, 1 - stl.resid.var() / (stl.trend + stl.resid).var())
print(f"Força da sazonalidade semanal: {forca_saz:.2f} | força da tendência: {forca_tend:.2f}  (0 = ausente, 1 = dominante)")
""")

md("### 7.2 ACF e PACF da série original")

code(r"""
def plot_acf_pacf(serie, titulo, lags=56, nome=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    plot_acf(serie, lags=lags, ax=axes[0], zero=False)
    plot_pacf(serie, lags=lags, ax=axes[1], zero=False, method="ywm")
    axes[0].set_title(f"ACF: {titulo}"); axes[1].set_title(f"PACF: {titulo}")
    for ax in axes:
        for k in range(SAZONALIDADE, lags + 1, SAZONALIDADE):
            ax.axvline(k, color="#C44E52", lw=0.6, ls=":")
    plt.tight_layout(); salvar(nome); plt.show()


plot_acf_pacf(y_treino, "série original", nome="fig16a_acf_pacf_original")
""")

md(r"""
ACF com decaimento **lento** e picos a cada **7 dias** (linhas vermelhas pontilhadas): sinal de não estacionariedade (nível que muda ao longo do tempo) e de sazonalidade semanal.
""")

md(r"""
### 7.3 Teste de Dickey-Fuller Aumentado (ADF)

- $H_0$: a série tem raiz unitária (**não estacionária**).
- $H_1$: a série é estacionária.

Rejeitamos $H_0$ se p-valor < 0,05.
""")

code(r"""
def teste_adf(serie, nome):
    estat, pvalor, lags, nobs, criticos, _ = adfuller(serie.dropna(), autolag="AIC")
    return {"série": nome, "estatística ADF": estat, "p-valor": pvalor, "lags usados": lags,
            "crítico 1%": criticos["1%"], "crítico 5%": criticos["5%"],
            "estacionária (5%)": "sim" if pvalor < 0.05 else "não"}


resultados_adf = [teste_adf(y_treino, "original")]
pd.DataFrame(resultados_adf).round(4)
""")

md(r"""
### 7.4 Diferenciação até a estacionariedade

O ADF sozinho pode aceitar a estacionariedade mesmo com sazonalidade forte, porque testa só raiz unitária no lag 1. Por isso a decisão combina o ADF com a ACF:

1. **Diferença simples** ($d = 1$): $\nabla y_t = y_t - y_{t-1}$, remove mudanças de nível e tendência.
2. **Diferença sazonal** ($D = 1$, $s = 7$): $\nabla_7 y_t = y_t - y_{t-7}$, remove o padrão semanal que permanece se a ACF ainda mostrar picos nos múltiplos de 7.
""")

code(r"""
y_d1 = y_treino.diff().dropna()
y_d1_s7 = y_treino.diff().diff(SAZONALIDADE).dropna()
y_s7 = y_treino.diff(SAZONALIDADE).dropna()

resultados_adf += [teste_adf(y_d1, "d=1"), teste_adf(y_s7, "D=1 (s=7)"), teste_adf(y_d1_s7, "d=1 + D=1 (s=7)")]
tabela_adf = pd.DataFrame(resultados_adf).round(4)
tabela_adf
""")

code(r"""
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
for ax, (s, nome) in zip(axes, [(y_d1, "d = 1"), (y_s7, "D = 1, s = 7"), (y_d1_s7, "d = 1 e D = 1, s = 7")]):
    ax.plot(s, lw=0.6); ax.set_title(f"Série diferenciada: {nome}")
plt.tight_layout(); plt.show()

plot_acf_pacf(y_d1, "d = 1", nome="fig16b_acf_pacf_d1")
plot_acf_pacf(y_d1_s7, "d = 1 e D = 1 (s = 7)", nome="fig16c_acf_pacf_d1_s7")
""")

md(r"""
### 7.5 Ajuste do modelo ARIMA

Ajustamos duas variantes da família ARIMA e escolhemos a ordem pelo **AIC** (que penaliza parâmetros em excesso):

- **ARIMA(p, d, q)** não sazonal, com $d$ definido acima. Base de comparação.
- **SARIMA(p, d, q)(P, D, Q)$_7$**: o mesmo ARIMA aplicado à série com a diferença sazonal; os termos $P, Q$ modelam a dependência entre a mesma semana-dia em semanas consecutivas, que a ACF mostrou.

Busca: $p, q \in \{0, 1, 2\}$, $P, Q \in \{0, 1\}$. Os cortes da ACF/PACF diferenciadas indicam essa faixa: poucos lags significativos fora dos múltiplos de 7.
""")

code(r"""
def ajustar(serie, ordem, ordem_saz=(0, 0, 0, 0)):
    return ARIMA(serie, order=ordem, seasonal_order=ordem_saz).fit()


def busca_aic(serie, d, D, s):
    resultados = []
    sazonais = list(product([0, 1], [0, 1])) if D else [(0, 0)]
    for p, q in product(range(3), range(3)):
        for P, Q in sazonais:
            os_ = (P, D, Q, s) if D else (0, 0, 0, 0)
            try:
                r = ajustar(serie, (p, d, q), os_)
                resultados.append({"ordem": (p, d, q), "sazonal": os_, "AIC": r.aic, "BIC": r.bic})
            except Exception as e:
                print("falhou", (p, d, q), os_, e)
    return pd.DataFrame(resultados).sort_values("AIC").reset_index(drop=True)


t0 = time.time()
busca_arima = busca_aic(y_treino, d=1, D=0, s=0)
busca_sarima = busca_aic(y_treino, d=1, D=1, s=SAZONALIDADE)
print(f"Busca concluída em {time.time() - t0:.0f} s")
print("\nMelhores ARIMA(p,d,q):"); print(busca_arima.head(3).to_string())
print("\nMelhores SARIMA(p,d,q)(P,D,Q)7:"); print(busca_sarima.head(5).to_string())
""")

code(r"""
ORDEM_ARIMA = busca_arima.loc[0, "ordem"]
ORDEM_SARIMA, ORDEM_SAZ = busca_sarima.loc[0, "ordem"], busca_sarima.loc[0, "sazonal"]

modelo_arima = ajustar(y_treino, ORDEM_ARIMA)
modelo = ajustar(y_treino, ORDEM_SARIMA, ORDEM_SAZ)
print(modelo.summary())
""")

md(r"""
### 7.6 Diagnóstico dos resíduos

Um bom modelo deixa como resíduo apenas **ruído branco**: média zero, variância constante e **sem autocorrelação**. Se sobrar autocorrelação, há estrutura que o modelo não capturou.

- **Ljung-Box**: $H_0$ = resíduos não autocorrelacionados até o lag *h*. Queremos p-valor > 0,05.
- **Jarque-Bera** (no `summary`): normalidade. Afeta a validade dos intervalos de confiança, não das previsões pontuais.
- **Gráficos**: resíduos no tempo, histograma vs. normal, Q-Q plot e correlograma.
""")

code(r"""
# Descarta os primeiros d + D*s resíduos, que são artefatos da inicialização das diferenças
corte_ini = ORDEM_SARIMA[1] + ORDEM_SAZ[1] * ORDEM_SAZ[3]
residuos = modelo.resid.iloc[corte_ini:]

fig = modelo.plot_diagnostics(figsize=(14, 8), lags=28)
plt.suptitle(f"Diagnóstico dos resíduos: SARIMA{ORDEM_SARIMA}{ORDEM_SAZ}", y=1.0)
plt.tight_layout(); salvar("fig17_residuos"); plt.show()

lb = acorr_ljungbox(residuos, lags=[7, 14, 21, 28], return_df=True)
lb["ruído branco (5%)"] = np.where(lb["lb_pvalue"] > 0.05, "sim", "não")
print(f"Média dos resíduos: {residuos.mean():.2f} kWh (desvio {residuos.std():.2f})")
lb.round(4)
""")

code(r"""
# Mesmo diagnóstico para o ARIMA não sazonal, para mostrar o que falta nele
res_arima = modelo_arima.resid.iloc[ORDEM_ARIMA[1]:]
lb_arima = acorr_ljungbox(res_arima, lags=[7, 14, 21, 28], return_df=True)
lb_arima["ruído branco (5%)"] = np.where(lb_arima["lb_pvalue"] > 0.05, "sim", "não")
print(f"Ljung-Box dos resíduos do ARIMA{ORDEM_ARIMA} (sem termo sazonal):")
lb_arima.round(4)
""")

md("### 7.7 Previsão e comparação com a base de teste")

code(r"""
def metricas(real, previsto):
    erro = real - previsto
    return {"MAE": np.abs(erro).mean(), "RMSE": np.sqrt((erro ** 2).mean()),
            "MAPE (%)": (np.abs(erro) / real.abs()).mean() * 100}


prev = modelo.get_forecast(steps=H_TESTE).summary_frame(alpha=0.05)
prev_arima = modelo_arima.get_forecast(steps=H_TESTE).summary_frame(alpha=0.05)
for p in (prev, prev_arima):
    p.index = y_teste.index

# Baseline ingênuo sazonal: repete a última semana do treino
naive = pd.Series(np.resize(y_treino.iloc[-SAZONALIDADE:].to_numpy(), H_TESTE), index=y_teste.index)

cobertura = ((y_teste >= prev["mean_ci_lower"]) & (y_teste <= prev["mean_ci_upper"])).mean() * 100
tabela_metricas = pd.DataFrame({
    f"SARIMA{ORDEM_SARIMA}{ORDEM_SAZ}": metricas(y_teste, prev["mean"]),
    f"ARIMA{ORDEM_ARIMA}": metricas(y_teste, prev_arima["mean"]),
    "Ingênuo sazonal (semana anterior)": metricas(y_teste, naive),
}).T
print(f"Cobertura do IC 95% do SARIMA no teste: {cobertura:.0f}% dos dias")
tabela_metricas.round(2)
""")

code(r"""
fig, ax = plt.subplots(figsize=(14, 5))
hist = y_treino.iloc[-120:]
ax.plot(hist, color="#4C72B0", lw=1, label="treino (últimos 120 dias)")
ax.plot(y_teste, color="black", lw=1.4, label="teste (real)")
ax.plot(prev["mean"], color="#C44E52", lw=1.6, label=f"SARIMA{ORDEM_SARIMA}{ORDEM_SAZ}")
ax.fill_between(prev.index, prev["mean_ci_lower"], prev["mean_ci_upper"], color="#C44E52", alpha=0.18, label="IC 95%")
ax.plot(prev_arima["mean"], color="#DD8452", lw=1.2, ls="--", label=f"ARIMA{ORDEM_ARIMA}")
ax.axvline(y_teste.index[0], color="gray", ls=":")
ax.set(title="Previsão vs. base de teste reservada", ylabel="kWh/dia")
ax.legend(fontsize=9, ncol=3, loc="upper left"); salvar("fig18_previsao_teste"); plt.show()
""")

md(r"""
### 7.8 Projeção futura

Com o modelo validado, reajustamos com a série completa (treino + teste) e projetamos os 30 dias seguintes, além do fim da base.
""")

code(r"""
modelo_final = ajustar(y, ORDEM_SARIMA, ORDEM_SAZ)
futuro = modelo_final.get_forecast(steps=30).summary_frame(alpha=0.05)

fig, ax = plt.subplots(figsize=(14, 4.5))
ax.plot(y.iloc[-120:], color="#4C72B0", lw=1, label="observado")
ax.plot(futuro["mean"], color="#C44E52", lw=1.6, label="projeção")
ax.fill_between(futuro.index, futuro["mean_ci_lower"], futuro["mean_ci_upper"], color="#C44E52", alpha=0.18,
                label="IC 95%")
ax.set(title=f"Projeção de 30 dias: SARIMA{ORDEM_SARIMA}{ORDEM_SAZ} ajustado na série completa", ylabel="kWh/dia")
ax.legend(); salvar("fig19_projecao"); plt.show()
futuro.head(10).round(1)
""")

# =============================================================================
# 8. Conclusões
# =============================================================================
md(r"""
## 8. Conclusões

> Os números abaixo são os da execução de referência. Como o pipeline é determinístico (semente fixa, sem amostragem), devem se repetir.

**Preparação dos dados**
- A base não tem `NaN` declarado nem timestamps duplicados, mas tem três tipos de ausência disfarçada: ~10 milhões de **zeros antes da entrada** de clientes, ~197 mil registros em **falhas longas de medição** e **~3 mil cliente-dias copiados** pela fonte (190 clientes repetem 19/12/2014 em 26/12/2014).
- O horário de verão gera um buraco (março, razão ≈ 0,3 em relação às horas vizinhas) e um pico (outubro, razão ≈ 1,45). Os dois foram corrigidos.
- Resultado: **264 clientes** com séries completas e regulares (horária e diária) de 2012 a 2014.

**Etapa 1: AGNES + DTW**
- *Average* preserva melhor as distâncias (cofenética 0,87 contra 0,80 do *ward*), mas em k ≥ 4 isola clientes sozinhos (grupos de tamanho 1).
- A silhueta aponta **ward com k = 2** (0,38, com 9 séries negativas, ~3%): perfil de **verão/comércio** contra perfil de **inverno/escritório**. A partir de k = 5 a silhueta cai para ~0,17 e as séries negativas passam de 30. O segundo melhor candidato é *average* com k = 3 (0,37, 8 negativas), alternativa defensável se o grupo quiser mais granularidade.

**Etapa 2: Matrix Profile** (medoide do maior grupo, horário, m = 24)
- **Motif:** duas terças-feiras (11/02 e 08/04/2014, a partir das 9h) com formato praticamente idêntico: o ciclo típico de dia útil é o padrão que mais se repete.
- **Discord:** **01/01/2014**, feriado de Ano-Novo. O consumo fica plano o dia todo, sem a rampa da manhã. O segundo maior começa às 17h de 24/12 e cobre a noite de Natal; o terceiro é 20/04/2014, domingo de **Páscoa**. O MP encontrou os feriados sem receber nenhum calendário.
- **Normalização Z:** multiplicar um dia normal por 1,8 empurra esse dia para o **top 5** de anomalias no MP sem normalização, enquanto no MP z-normalizado ele fica entre os **menos** anômalos. Sem Z, o MP sem normalizar também aponta 24/12 só porque o nível é baixo. A normalização separa "formato estranho" de "escala diferente".

**Etapa 3: ARIMA**
- Série original não estacionária (ADF p = 0,32). Com **d = 1** já passa no ADF, mas a ACF ainda mostra picos a cada 7 dias, por isso também aplicamos **D = 1 com s = 7**.
- Modelo escolhido pelo AIC: **SARIMA(2,1,2)(1,1,1)₇**. Os resíduos passam no Ljung-Box em todos os lags testados (p > 0,3) e se comportam como ruído branco. O ARIMA(2,1,1) sem termo sazonal **falha** no Ljung-Box (p ≈ 0), o que mostra que a sazonalidade semanal precisa ser modelada.
- Ressalvas do diagnóstico: o MA sazonal estimado ficou em −1,00, no limite da invertibilidade. Isso indica que a diferença sazonal mais o MA se cancelam e que o padrão semanal é quase determinístico; o modelo continua válido para previsão. Os resíduos não são normais (Jarque-Bera p < 0,01, curtose ≈ 21) nem homocedásticos (H = 1,45). As caudas vêm dos feriados, que geram choques grandes e raros. Por isso o IC 95% deve ser lido como aproximado.
- No teste (8 semanas): **MAPE 5,2%** contra 6,0% do ARIMA não sazonal e 5,4% do ingênuo sazonal; o IC 95% cobriu 98% dos dias. O maior erro é o **Natal** (25/12), que nenhum modelo sem variável de feriado consegue prever. Um próximo passo natural seria um SARIMAX com variáveis indicadoras de feriados.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
destino = RAIZ / "pipeline_series_temporais.ipynb"
nbf.write(nb, destino)
print(f"Notebook gerado: {destino} ({len(cells)} células)")
