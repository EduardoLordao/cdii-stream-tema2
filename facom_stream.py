"""
facom_stream.py
================
Módulo comum do grupo para o Projeto Final de Ciência de Dados II (FACOM32701/UFU)
Tema 2 – Data Stream Clustering (STREAM).

Centraliza tudo o que define o STREAM de dados usado por TODOS os integrantes,
para que a implementação (I3), a biblioteca de referência (I3) e o protocolo de
avaliação (I4) rodem exatamente sobre o mesmo fluxo:

    * carregamento da base real (Forest Covertype) e geração da base sintética;
    * verificação de valores faltantes e limpeza;
    * ordem de chegada dos objetos;
    * normalização incremental (sem uso de dados futuros);
    * impressão digital (fingerprint) do stream;
    * divisão em janelas;
    * baseline batch (k-means) por janela: silhueta, ARI, pureza, SSE e tempo.

Uso típico:
    import facom_stream as fs
    Xr, yr, nomes = fs.carregar_covertype()
    Xz = fs.normalizar_incremental(Xr)
    print(fs.impressao_digital(Xz, yr))
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuração do grupo (ALTERAR AQUI e em nenhum outro lugar)
# ---------------------------------------------------------------------------
CODIGO_GRUPO = "G5"           # código do grupo (preencher com o código oficial)
SEMENTE = int(hashlib.sha256(CODIGO_GRUPO.encode()).hexdigest(), 16) % (2**31)

N_MAX_REAL = 100_000          # nº de objetos da base real usados no stream
TAMANHO_JANELA = 2_000        # objetos por janela (janelas disjuntas / tumbling)
K_REAL = 7                    # Covertype tem 7 tipos de cobertura florestal

N_SINT = 40_000               # nº de objetos da base sintética
K_SINT = 4                    # nº de grupos da base sintética
DRIFT_ABRUPTO_EM = 0.6        # fração do stream onde ocorre o drift abrupto

# 10 atributos numéricos contínuos do Covertype (os 44 restantes são binários
# one-hot de Wilderness_Area e Soil_Type).
ATRIBUTOS_NUMERICOS_COVTYPE = [
    "Elevation", "Aspect", "Slope",
    "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]


# ---------------------------------------------------------------------------
# 1. Bases de dados
# ---------------------------------------------------------------------------
def carregar_covertype_df(n_max: int | None = N_MAX_REAL) -> pd.DataFrame:
    """Carrega o Forest Covertype (sklearn) como DataFrame, NA ORDEM ORIGINAL
    do arquivo (ordem de chegada do stream). Coluna alvo: 'Cover_Type'."""
    from sklearn.datasets import fetch_covtype

    bunch = fetch_covtype(as_frame=True)
    df = bunch.frame.copy()
    # garante nomes canônicos para os 10 primeiros atributos (contínuos)
    cols = list(df.columns)
    ren = {cols[i]: ATRIBUTOS_NUMERICOS_COVTYPE[i] for i in range(10)}
    df = df.rename(columns=ren)
    if n_max is not None:
        df = df.iloc[:n_max].reset_index(drop=True)
    return df


def relatorio_qualidade(df: pd.DataFrame, alvo: str) -> pd.DataFrame:
    """Valores faltantes, tipos, nº de valores distintos e colunas constantes."""
    rel = pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "faltantes": df.isna().sum(),
        "pct_faltantes": (df.isna().mean() * 100).round(3),
        "distintos": df.nunique(),
    })
    rel["constante"] = rel["distintos"] <= 1
    rel.index.name = "atributo"
    return rel


def limpar(df: pd.DataFrame, alvo: str, atributos: list[str]) -> tuple[pd.DataFrame, dict]:
    """Limpeza SEM reordenar o stream:
    - remove linhas com faltantes (se houver) em atributos/alvo;
    - converte atributos para float;
    - remove atributos constantes.
    Duplicatas NÃO são removidas: em stream, objetos repetidos chegam de fato
    (apenas contamos e reportamos). Retorna (df_limpo, resumo)."""
    n0 = len(df)
    df = df.dropna(subset=atributos + [alvo]).copy()
    n_faltantes = n0 - len(df)
    df[atributos] = df[atributos].astype(float)
    constantes = [c for c in atributos if df[c].nunique() <= 1]
    atributos_ok = [c for c in atributos if c not in constantes]
    resumo = {
        "objetos_iniciais": n0,
        "removidos_por_faltantes": n_faltantes,
        "duplicatas_completas(mantidas)": int(df.duplicated(subset=atributos + [alvo]).sum()),
        "atributos_constantes_removidos": constantes,
        "objetos_finais": len(df),
        "atributos_finais": len(atributos_ok),
    }
    return df.reset_index(drop=True)[atributos_ok + [alvo]], resumo


def carregar_covertype(n_max: int | None = N_MAX_REAL):
    """Atalho: retorna X (n×10, float), y (rótulos 0..6) e nomes dos atributos,
    já limpos e na ordem de chegada original."""
    df = carregar_covertype_df(n_max)
    df, _ = limpar(df, "Cover_Type", ATRIBUTOS_NUMERICOS_COVTYPE)
    nomes = [c for c in df.columns if c != "Cover_Type"]
    X = df[nomes].to_numpy(dtype=float)
    y = df["Cover_Type"].to_numpy().astype(int) - 1
    return X, y, nomes


def gerar_sintetica(n: int = N_SINT, k: int = K_SINT, d: int = 2,
                    drift_em: float = DRIFT_ABRUPTO_EM, seed: int = SEMENTE,
                    desvio: float = 1.5):
    """Base sintética rotulada (k gaussianas em d dimensões) com dois tipos de
    concept drift, para testar o comportamento do STREAM:
      * drift INCREMENTAL: os centros andam lentamente ao longo de todo o stream;
      * drift ABRUPTO: em `drift_em`·n os centros saltam para novas posições.
    Os objetos chegam intercalados (classe sorteada a cada instante).
    Retorna X (n×d), y (n,) e info (instante do drift, centros iniciais e pós-drift)."""
    rng = np.random.default_rng(seed)
    c_ini = rng.uniform(-8, 8, size=(k, d))
    velocidade = rng.normal(0, 1, size=(k, d))
    velocidade /= np.linalg.norm(velocidade, axis=1, keepdims=True)
    deslocamento_total = 3.0                         # quanto cada centro anda
    salto = rng.uniform(-8, 8, size=(k, d))         # posições após o drift
    t_drift = int(drift_em * n)

    y = rng.integers(0, k, size=n)
    t = np.arange(n) / n
    centros_t = c_ini[y] + (deslocamento_total * t)[:, None] * velocidade[y]
    apos = np.arange(n) >= t_drift
    centros_t[apos] = salto[y[apos]] + (deslocamento_total * t[apos])[:, None] * velocidade[y[apos]]
    X = centros_t + rng.normal(0, desvio, size=(n, d))
    info = {"t_drift_abrupto": t_drift, "centros_iniciais": c_ini, "centros_pos_drift": salto}
    return X, y, info


# ---------------------------------------------------------------------------
# 2. Normalização incremental (sem dados futuros)
# ---------------------------------------------------------------------------
class NormalizadorIncremental:
    """Z-score incremental com o algoritmo de Welford (estável numericamente).

    learn_one(x): atualiza n, média e M2 com o objeto x (já visto).
    transform_one(x): (x - média) / desvio usando SÓ objetos vistos até agora.
    Memória O(d) e tempo O(d) por objeto — compatível com o cenário de stream.
    """

    def __init__(self, eps: float = 1e-12):
        self.n = 0
        self.media = None
        self.m2 = None
        self.eps = eps

    def learn_one(self, x: np.ndarray) -> "NormalizadorIncremental":
        x = np.asarray(x, dtype=float)
        if self.media is None:
            self.media = np.zeros_like(x)
            self.m2 = np.zeros_like(x)
        self.n += 1
        delta = x - self.media
        self.media += delta / self.n
        self.m2 += delta * (x - self.media)
        return self

    @property
    def desvio(self) -> np.ndarray:
        if self.n < 2:
            return np.ones_like(self.media)
        return np.sqrt(self.m2 / (self.n - 1))

    def transform_one(self, x: np.ndarray) -> np.ndarray:
        dp = self.desvio
        dp = np.where(dp < self.eps, 1.0, dp)
        return (np.asarray(x, dtype=float) - self.media) / dp


def normalizar_incremental(X: np.ndarray, registrar_estatisticas: bool = False):
    """Percorre o stream na ordem: para cada objeto, ATUALIZA as estatísticas
    com ele (learn_one) e então o transforma (transform_one). Nenhum objeto
    futuro influencia a transformação de um objeto passado.
    Se registrar_estatisticas=True, retorna também médias e desvios ao longo do tempo."""
    norm = NormalizadorIncremental()
    Z = np.empty_like(X, dtype=float)
    medias = np.empty_like(Z) if registrar_estatisticas else None
    desvios = np.empty_like(Z) if registrar_estatisticas else None
    for i, x in enumerate(X):
        norm.learn_one(x)
        Z[i] = norm.transform_one(x)
        if registrar_estatisticas:
            medias[i] = norm.media
            desvios[i] = norm.desvio
    if registrar_estatisticas:
        return Z, medias, desvios
    return Z


def normalizar_global(X: np.ndarray) -> np.ndarray:
    """StandardScaler ajustado na base INTEIRA (usa dados futuros; só para comparação)."""
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit_transform(X)


# ---------------------------------------------------------------------------
# 3. Stream, janelas e impressão digital
# ---------------------------------------------------------------------------
def janelas(n: int, tamanho: int = TAMANHO_JANELA):
    """Índices (início, fim) de janelas disjuntas; a última, se incompleta, é descartada
    quando tiver menos da metade do tamanho."""
    out = []
    for ini in range(0, n, tamanho):
        fim = min(ini + tamanho, n)
        if fim - ini >= tamanho // 2:
            out.append((ini, fim))
    return out


def iterar_stream(X: np.ndarray, y: np.ndarray | None = None, como_dict: bool = False):
    """Gera os objetos um a um, na ordem de chegada. como_dict=True gera dicts
    {indice_atributo: valor} no formato esperado pelo River (learn_one/predict_one)."""
    for i in range(len(X)):
        x = {j: float(v) for j, v in enumerate(X[i])} if como_dict else X[i]
        yield (x, None if y is None else int(y[i]))


def impressao_digital(X: np.ndarray, y: np.ndarray | None = None, n_hex: int = 16) -> str:
    """SHA-256 do stream (valores em float64 arredondados a 6 casas + rótulos, na ordem).
    Qualquer mudança de ordem, limpeza ou normalização altera a impressão digital,
    o que permite verificar que todos os integrantes usaram o mesmo stream."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.round(np.asarray(X, dtype=np.float64), 6)).tobytes())
    if y is not None:
        h.update(np.ascontiguousarray(np.asarray(y, dtype=np.int64)).tobytes())
    return h.hexdigest()[:n_hex]


# ---------------------------------------------------------------------------
# 4. Métricas e baseline batch por janela
# ---------------------------------------------------------------------------
def pureza(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pureza: para cada grupo, conta a classe majoritária; soma e divide por n."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    total = 0
    for c in np.unique(y_pred):
        _, cont = np.unique(y_true[y_pred == c], return_counts=True)
        total += cont.max()
    return total / len(y_true)


def sse(X: np.ndarray, rotulos: np.ndarray, centros: np.ndarray) -> float:
    """Soma dos quadrados das distâncias euclidianas de cada objeto ao seu centro."""
    return float(((X - centros[rotulos]) ** 2).sum())


def kmeans_batch_por_janela(X: np.ndarray, y: np.ndarray, k: int,
                            tamanho: int = TAMANHO_JANELA, seed: int = SEMENTE,
                            n_init: int = 10, base: str = "") -> pd.DataFrame:
    """Baseline batch: roda k-means (sklearn, Euclidiana) DO ZERO em cada janela e
    registra silhueta, ARI, pureza, SSE e tempo. É a referência para o
    SSE_stream / SSE_batch e para o ARI do STREAM na mesma janela."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    linhas = []
    for j, (ini, fim) in enumerate(janelas(len(X), tamanho)):
        Xj, yj = X[ini:fim], y[ini:fim]
        t0 = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Xj)
        dt = time.perf_counter() - t0
        rot = km.labels_
        sil = silhouette_score(Xj, rot, metric="euclidean") if len(np.unique(rot)) > 1 else np.nan
        linhas.append({
            "base": base, "janela": j, "inicio": ini, "fim": fim,
            "silhueta": sil,
            "ARI": adjusted_rand_score(yj, rot),
            "pureza": pureza(yj, rot),
            "SSE": float(km.inertia_),
            "tempo_s": dt,
            "classes_na_janela": int(len(np.unique(yj))),
        })
    return pd.DataFrame(linhas)


def resumo_config() -> dict:
    return {
        "CODIGO_GRUPO": CODIGO_GRUPO, "SEMENTE": SEMENTE,
        "N_MAX_REAL": N_MAX_REAL, "TAMANHO_JANELA": TAMANHO_JANELA, "K_REAL": K_REAL,
        "N_SINT": N_SINT, "K_SINT": K_SINT, "DRIFT_ABRUPTO_EM": DRIFT_ABRUPTO_EM,
    }
