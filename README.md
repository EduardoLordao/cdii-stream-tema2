# Projeto Final – Ciência de Dados II (FACOM32701/UFU)
## Tema 2 – Data Stream Clustering (STREAM)

Agrupamento de fluxos contínuos de dados com o algoritmo **STREAM** (k-means por blocos com centros ponderados),
implementado do zero em Python/numpy, validado contra `river.cluster.STREAMKMeans` e comparado com o **k-means batch**.

**Pergunta central:** quanto de qualidade se perde, e quanto de memória e tempo se ganha, ao trocar o k-means batch pelo
STREAM? As propriedades teóricas do algoritmo se confirmam empiricamente?

### Integrantes
| Nome | Matrícula |
|---|---|
| Felipe Moneda Gilioli | 12321BSI256 |
| Eduardo Lordão Oliveira | 12321BSI260 |
| Isabelle Alves Florêncio | 12321BSI291 |
| Poliana Rezende Chagas | 12321BSI271 |

- **Código do grupo:** `G5`
- **Impressão digital do stream:** base real = `8fbbcc21f4e710de` · base sintética = `2360df8bd29d3168`
  *(gerada pelo notebook, seção 7, e salva em `resultados/impressao_digital.json`)*
- **Vídeo (10 min):** [click here](https://drive.google.com/file/d/1cFeTJFL6sNgwxdKtdVUHpYXYvE5s4lG7/view?usp=sharing)

### Estrutura do repositório
```
CDII_STREAM_Tema2.ipynb   # pipeline completo da parte prática, executável do início ao fim
stream_kmeans.py          # implementação do STREAM pela equipe (learn_one / predict_one), sem bibliotecas de agrupamento
facom_stream.py           # stream comum: bases, limpeza, ordem de chegada, normalização incremental,
                          # janelas, impressão digital, métricas e baseline k-means por janela
dados/                    # streams prontos (.npz), gerados pelo notebook
resultados/               # tabelas (.csv) e resumo (.json), gerados pelo notebook
figuras/                  # gráficos (.png), gerados pelo notebook
requirements.txt
```

### Conteúdo do notebook
| Seção | Conteúdo |
|---|---|
| 1–3 | Bases (Covertype real + sintética com drift), valores faltantes, limpeza e ordem de chegada |
| 4 | Normalização incremental (Welford) × `StandardScaler` na base inteira |
| 5–6 | Análise exploratória (estatísticas, dispersão, PCA) e escolha da métrica de distância (Euclidiana) |
| 7 | Impressão digital do stream |
| 8 | Baseline: k-means batch por janela (silhueta, ARI, pureza, SSE, tempo) |
| 9 | Implementação do STREAM + exemplo numérico passo a passo |
| 10–12 | Experimento 1 (equipe × River) e protocolo de avaliação (ARI, pureza, silhueta, SSE_stream/SSE_batch, nº de micro-clusters, pico de memória com `tracemalloc`, objetos/s) |
| 13 | Experimento 2: sensibilidade ao tamanho do bloco e verificação da complexidade |
| 14 | Resposta à pergunta central (`resultados/resumo_final.json`) |

### Bases de dados
- **Real:** Forest Covertype (`sklearn.datasets.fetch_covtype`): primeiros 100.000 objetos na ordem original do arquivo,
  10 atributos contínuos, 7 classes (o rótulo é usado só em ARI e pureza).
- **Sintética:** 4 gaussianas 2D com drift incremental e drift abrupto em 60% do stream (`facom_stream.gerar_sintetica`).

### Como reproduzir
**Google Colab (recomendado)**
1. Acesse https://colab.research.google.com → *Arquivo → Abrir notebook → GitHub*, cole
   `https://github.com/EduardoLordao/cdii-stream-tema2` e abra `CDII_STREAM_Tema2.ipynb`.
2. *Ambiente de execução → Executar tudo*. A primeira célula clona o repositório e instala o `river`; o Covertype é baixado
   automaticamente (~11 MB). Tempo total: cerca de 5 a 10 minutos.
3. A última célula baixa `saidas_pipeline.zip` com `dados/`, `resultados/` e `figuras/`.

**Localmente**
```
git clone https://github.com/EduardoLordao/cdii-stream-tema2.git
cd cdii-stream-tema2
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook CDII_STREAM_Tema2.ipynb
```

Todos os parâmetros globais (código do grupo/semente, nº de objetos, tamanho da janela, k) ficam **apenas** em
`facom_stream.py`. Os parâmetros dos experimentos (`M_EXP1`, `TOLERANCIA_ARI`, `VALORES_M`) ficam nas células das seções 11 e 13.

### Referências
- Guha, S.; Mishra, N.; Motwani, R.; O'Callaghan, L. *Clustering Data Streams*. FOCS, 2000.
- O'Callaghan, L.; Mishra, N.; Meyerson, A.; Guha, S.; Motwani, R. *Streaming-Data Algorithms for High-Quality Clustering*. ICDE, 2002.
- Montiel, J. et al. *River: machine learning for streaming data in Python*. JMLR, 2021.
