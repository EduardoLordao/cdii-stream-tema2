# Projeto Final – Ciência de Dados II (FACOM32701/UFU)
## Tema 2 – Data Stream Clustering (STREAM)

Agrupamento em fluxo contínuo com o algoritmo **STREAM** (k-means por blocos com centros ponderados), validado contra
`river.cluster.STREAMKMeans` e comparado com o **k-means batch**.

**Pergunta central:** quanto de qualidade se perde, e quanto de memória e tempo se ganha, ao trocar o k-means batch pelo
STREAM? As propriedades teóricas do algoritmo se confirmam empiricamente?

### Integrantes
| Nome | Matrícula | Parte |
|---|---|---|
| (preencher) | (preencher) | I1 – Teoria e slides |
| Eduardo (sobrenome) | (preencher) | I2 – Dados, pré-processamento, EDA e baseline |
| (preencher) | (preencher) | I3 – Implementação e Experimento 1 |
| (preencher) | (preencher) | I4 – Protocolo de avaliação e Experimento 2 |

- **Código do grupo:** `GXX` (preencher; é o mesmo valor de `CODIGO_GRUPO` em `facom_stream.py`)
- **Impressão digital do stream:** base real = `(preencher)`, base sintética = `(preencher)`
  (gerada pelo notebook `01_dados_eda_baseline.ipynb` em `resultados/impressao_digital.json`)
- **Vídeo (8–10 min):** (link do YouTube/Drive)

### Estrutura do repositório
```
facom_stream.py                 # módulo comum: bases, limpeza, ordem, normalização incremental, janelas,
                                # impressão digital, métricas e baseline k-means por janela
01_dados_eda_baseline.ipynb     # I2 – dados, pré-processamento, EDA, métrica, baseline batch
02_stream_implementacao.ipynb   # I3 – STREAM do zero (learn_one/predict_one) + Experimento 1 (vs River)
03_avaliacao_sensibilidade.ipynb# I4 – protocolo de avaliação + Experimento 2 (tamanho do bloco)
stream_kmeans.py                # I3 – classe STREAM da equipe (sem chamar a biblioteca)
dados/                          # streams prontos (.npz) gerados pelo notebook 01
resultados/                     # tabelas (.csv / .json)
figuras/                        # gráficos (.png)
requirements.txt
```

### Bases de dados
- **Real:** Forest Covertype (`sklearn.datasets.fetch_covtype`), primeiros 100.000 objetos na ordem original,
  10 atributos contínuos, 7 classes (rótulo usado só para ARI e pureza).
- **Sintética:** 4 gaussianas 2D com drift incremental e drift abrupto em 60% do stream (`fs.gerar_sintetica`).

### Como reproduzir
**No Google Colab:**
1. Abra o Colab → *Arquivo → Abrir notebook → GitHub* e cole a URL deste repositório.
2. Na primeira célula, rode:
   ```
   !git clone https://github.com/<usuario>/<repositorio>.git
   %cd <repositorio>
   !pip install -r requirements.txt
   ```
3. Execute os notebooks **em ordem**: `01` → `02` → `03` (*Ambiente de execução → Executar tudo*).
   O `01` baixa o Covertype (~11 MB) e gera `dados/` e `resultados/`, que os outros usam.

**Localmente:**
```
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Parâmetros globais (semente, nº de objetos, tamanho da janela, k) ficam **apenas** em `facom_stream.py`.
Todos os resultados usam a mesma semente, derivada do código do grupo.
