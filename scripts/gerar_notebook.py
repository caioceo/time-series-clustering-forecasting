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

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
destino = RAIZ / "pipeline_series_temporais.ipynb"
nbf.write(nb, destino)
print(f"Notebook gerado: {destino} ({len(cells)} células)")
