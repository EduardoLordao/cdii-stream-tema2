"""
stream_kmeans.py
================
Implementação do algoritmo STREAM (Guha, Mishra, Motwani & O'Callaghan, 2000;
O'Callaghan et al., 2002) feita do zero em Python/numpy pela equipe.
NÃO usa nenhuma implementação de biblioteca (River, scikit-learn etc.).

Ideia (dividir e conquistar com centros ponderados):
  1. Os objetos chegam um a um e vão para um buffer de tamanho m (o "bloco").
  2. Bloco cheio -> k-means ponderado no bloco -> k centros, cada um com peso =
     nº de objetos que ele representa. O bloco é descartado (memória O(m)).
  3. Os centros ponderados vão para o nível 1. Quando um nível acumula m centros,
     eles são agrupados de novo em k centros ponderados que sobem para o nível
     seguinte (hierarquia de resumos; nº de níveis = O(log_{m/k}(n/m))).
  4. Fase offline (consulta): k-means ponderado sobre TODOS os centros retidos
     (+ objetos ainda no buffer, peso 1) -> k centros finais.
predict_one(x) atribui x ao centro final mais próximo (distância Euclidiana).

Complexidade:
  * espaço: O(m · d · L), L = nº de níveis (log_{m/k}(n/m)) -> sublinear em n;
  * tempo amortizado por objeto: O(k · d · I) (I = iterações do k-means), pois
    um k-means de custo O(m·k·d·I) é pago a cada m objetos.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# k-means ponderado (k-means++ ponderado + Lloyd ponderado)
# ---------------------------------------------------------------------------
def _dist2(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Distâncias Euclidianas ao quadrado entre linhas de X (n×d) e C (k×d)."""
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)


def _kmeanspp(X, w, k, rng):
    """Inicialização k-means++ ponderada: P(escolher x) ∝ w(x) · D(x)²."""
    n = len(X)
    idx = [rng.choice(n, p=w / w.sum())]
    d2 = _dist2(X, X[idx]).ravel()
    for _ in range(1, k):
        p = w * d2
        s = p.sum()
        nxt = rng.choice(n, p=p / s) if s > 0 else rng.choice(n)
        idx.append(nxt)
        d2 = np.minimum(d2, _dist2(X, X[[nxt]]).ravel())
    return X[idx].copy()


def kmeans_ponderado(X, w, k, rng, n_init=3, max_iter=50, tol=1e-6):
    """Minimiza  Σ_i w_i · ||x_i − c(x_i)||²  (SSE ponderado).
    Retorna (centros k×d, pesos dos centros k, sse)."""
    X = np.asarray(X, float)
    w = np.asarray(w, float)
    if len(X) <= k:                       # poucos pontos: cada um é um centro
        return X.copy(), w.copy(), 0.0
    melhor = None
    for _ in range(n_init):
        C = _kmeanspp(X, w, k, rng)
        for _ in range(max_iter):
            D = _dist2(X, C)
            rot = D.argmin(axis=1)
            novoC = C.copy()
            for j in range(k):
                m = rot == j
                if m.any():
                    novoC[j] = np.average(X[m], axis=0, weights=w[m])
                else:                     # centro vazio: reinicia no ponto mais distante
                    novoC[j] = X[(w * D.min(axis=1)).argmax()]
            desloc = ((novoC - C) ** 2).sum()
            C = novoC
            if desloc <= tol:
                break
        D = _dist2(X, C)
        rot = D.argmin(axis=1)
        sse = float((w * D[np.arange(len(X)), rot]).sum())
        if melhor is None or sse < melhor[2]:
            pesos = np.bincount(rot, weights=w, minlength=k)
            melhor = (C, pesos, sse)
    C, pesos, sse = melhor
    vivos = pesos > 0                     # descarta centros sem peso
    return C[vivos], pesos[vivos], sse


# ---------------------------------------------------------------------------
# STREAM
# ---------------------------------------------------------------------------
class STREAM:
    """STREAM: k-means por blocos com centros ponderados.

    Parâmetros
    ----------
    n_clusters : k, nº de grupos finais.
    chunk_size : m, tamanho do bloco (e capacidade de cada nível de centros).
    n_init, max_iter : parâmetros do k-means ponderado interno.
    incluir_buffer : se True, a fase offline também usa os objetos ainda no buffer.
    seed : semente (reprodutibilidade).
    """

    def __init__(self, n_clusters=7, chunk_size=1000, n_init=3, max_iter=50,
                 incluir_buffer=True, seed=0):
        self.k = n_clusters
        self.m = chunk_size
        self.n_init = n_init
        self.max_iter = max_iter
        self.incluir_buffer = incluir_buffer
        self.rng = np.random.default_rng(seed)
        self._buffer: list[np.ndarray] = []
        self.niveis: list[tuple[np.ndarray, np.ndarray]] = []   # [(centros, pesos)] por nível
        self.n_vistos = 0
        self._centros_finais = None
        self._sujo = True

    # ------------------------------------------------------------- online
    def learn_one(self, x):
        x = self._vetor(x)
        self._buffer.append(x)
        self.n_vistos += 1
        self._sujo = True
        if len(self._buffer) >= self.m:
            B = np.vstack(self._buffer)
            C, W, _ = kmeans_ponderado(B, np.ones(len(B)), self.k, self.rng,
                                       self.n_init, self.max_iter)
            self._buffer = []
            self._subir(0, C, W)
        return self

    def _subir(self, nivel, C, W):
        """Adiciona centros ponderados ao nível; se o nível encher (≥ m), resume
        em k centros e promove ao nível seguinte."""
        if nivel == len(self.niveis):
            self.niveis.append((np.empty((0, C.shape[1])), np.empty(0)))
        Cn, Wn = self.niveis[nivel]
        Cn, Wn = np.vstack([Cn, C]), np.concatenate([Wn, W])
        if len(Cn) >= self.m:
            C2, W2, _ = kmeans_ponderado(Cn, Wn, self.k, self.rng, self.n_init, self.max_iter)
            self.niveis[nivel] = (np.empty((0, C.shape[1])), np.empty(0))
            self._subir(nivel + 1, C2, W2)
        else:
            self.niveis[nivel] = (Cn, Wn)

    # ------------------------------------------------------------ offline
    def centros_retidos(self):
        """Todos os centros ponderados guardados (+ buffer, se incluir_buffer)."""
        Cs = [c for c, _ in self.niveis if len(c)]
        Ws = [w for _, w in self.niveis if len(w)]
        if self.incluir_buffer and self._buffer:
            Cs.append(np.vstack(self._buffer))
            Ws.append(np.ones(len(self._buffer)))
        if not Cs:
            return None, None
        return np.vstack(Cs), np.concatenate(Ws)

    @property
    def centros(self):
        """k centros finais (fase offline, recalculada só quando o modelo mudou)."""
        if self._sujo:
            C, W = self.centros_retidos()
            if C is not None:
                self._centros_finais, _, _ = kmeans_ponderado(
                    C, W, self.k, self.rng, max(self.n_init, 5), self.max_iter)
            self._sujo = False
        return self._centros_finais

    def predict_one(self, x):
        C = self.centros
        if C is None:
            return 0
        x = self._vetor(x)
        return int(((C - x) ** 2).sum(axis=1).argmin())

    # -------------------------------------------------------- utilidades
    @property
    def n_centros_retidos(self) -> int:
        """Tamanho do resumo em memória (nº de centros/micro-clusters + buffer)."""
        return int(sum(len(c) for c, _ in self.niveis) + len(self._buffer))

    @property
    def n_niveis(self) -> int:
        return len(self.niveis)

    @staticmethod
    def _vetor(x):
        if isinstance(x, dict):
            return np.fromiter((x[j] for j in sorted(x)), float)
        return np.asarray(x, float)
