"""Núcleo numérico para la tasa esperada de monofacts con pesos Pareto normalizados.

Calcula las probabilidades inducidas en espacio logarítmico (log-sum-exp) para evitar
desbordamientos en colas muy pesadas (gamma pequeño) y reporta media y error estándar
Monte Carlo mediante el estimador condicionado de Rao-Blackwell.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
from scipy.special import logsumexp


def child_rng(base_seed: int, stream_id: int) -> np.random.Generator:
    """Genera un RNG determinista e independiente por experimento."""
    ss = np.random.SeedSequence([int(base_seed), int(stream_id)])
    return np.random.default_rng(ss)


def log_pareto_probabilities(
    gamma: float, ell: int, n_rep: int, rng: np.random.Generator
) -> np.ndarray:
    """Genera log(P_i) para pesos W_i ~ Pareto(1, gamma) normalizados en espacio log.

    Como log(W_i) = E_i / gamma con E_i ~ Exp(1), usar log-sum-exp elimina overflow
    incluso para gamma arbitrariamente pequeño y evita truncamiento artificial.
    """
    if gamma <= 0:
        raise ValueError("gamma debe ser estrictamente positivo.")
    if ell < 2:
        raise ValueError("ell debe ser al menos 2.")
    if n_rep < 1:
        raise ValueError("n_rep debe ser positivo.")

    log_w = rng.exponential(scale=1.0 / float(gamma), size=(int(n_rep), int(ell)))
    log_z = logsumexp(log_w, axis=1, keepdims=True)
    return log_w - log_z


def conditional_mf_from_log_probs(log_p: np.ndarray, m: int) -> np.ndarray:
    """Evalúa E[MF_hat(S) | W] = (1/ell) * sum_i m * P_i * (1 - P_i)^(m-1) en espacio estable."""
    m_int = int(m)
    if m_int < 1:
        raise ValueError("m debe ser al menos 1.")
    if m_int == 1:
        return np.full(log_p.shape[0], 1.0 / log_p.shape[1], dtype=float)

    # 1 - p = -expm1(log_p), preciso incluso cuando p -> 1 o p -> 0
    one_minus_p = np.maximum(-np.expm1(log_p), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_term = math.log(m_int) + log_p + (m_int - 1) * np.log(one_minus_p)
    terms = np.where(one_minus_p > 0.0, np.exp(log_term), 0.0)
    return terms.mean(axis=1)


def uniform_reference(ell: int, m: int) -> float:
    """Valor exacto en el régimen uniforme p_i = 1/ell."""
    ell_f = float(ell)
    m_i = int(m)
    return (m_i / ell_f) * ((1.0 - 1.0 / ell_f) ** (m_i - 1))


def estimate_e_mf_stats(
    gamma: float,
    ell: int,
    m: int,
    n_rep: int = 100_000,
    chunk_size: int = 20_000,
    rng: np.random.Generator | None = None,
) -> Tuple[float, float]:
    """Estima (E_MF, SE) usando acumulación estable por bloques (algoritmo de Chan)."""
    if rng is None:
        rng = np.random.default_rng()
    n_rep = int(n_rep)
    chunk_size = int(chunk_size)

    n_total = 0
    mean = 0.0
    m2 = 0.0
    for start in range(0, n_rep, chunk_size):
        cur = min(chunk_size, n_rep - start)
        log_p = log_pareto_probabilities(gamma, ell, cur, rng)
        vals = conditional_mf_from_log_probs(log_p, m)

        c_mean = float(vals.mean())
        c_m2 = float(np.sum((vals - c_mean) ** 2))
        if n_total == 0:
            mean = c_mean
            m2 = c_m2
            n_total = cur
        else:
            delta = c_mean - mean
            new_n = n_total + cur
            mean += delta * (cur / new_n)
            m2 += c_m2 + (delta ** 2) * (n_total * cur / new_n)
            n_total = new_n

    var = m2 / max(n_total - 1, 1)
    se = math.sqrt(var / n_total)
    return mean, se


def estimate_e_mf_many_m_stats(
    gamma: float,
    ell: int,
    m_values: Iterable[int],
    n_rep: int = 100_000,
    chunk_size: int = 20_000,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Estima E_MF y SE simultáneamente para múltiples m compartiendo pesos Pareto."""
    if rng is None:
        rng = np.random.default_rng()
    m_arr = np.array(sorted(set(int(v) for v in m_values)), dtype=int)
    n_rep = int(n_rep)
    chunk_size = int(chunk_size)

    k = len(m_arr)
    n_total = 0
    means = np.zeros(k, dtype=float)
    m2s = np.zeros(k, dtype=float)

    for start in range(0, n_rep, chunk_size):
        cur = min(chunk_size, n_rep - start)
        log_p = log_pareto_probabilities(gamma, ell, cur, rng)
        for idx, m in enumerate(m_arr):
            vals = conditional_mf_from_log_probs(log_p, int(m))
            c_mean = float(vals.mean())
            c_m2 = float(np.sum((vals - c_mean) ** 2))
            if n_total == 0:
                means[idx] = c_mean
                m2s[idx] = c_m2
            else:
                delta = c_mean - means[idx]
                new_n = n_total + cur
                means[idx] += delta * (cur / new_n)
                m2s[idx] += c_m2 + (delta ** 2) * (n_total * cur / new_n)
        n_total += cur

    se = np.sqrt((m2s / max(n_total - 1, 1)) / n_total)
    return pd.DataFrame({"m": m_arr, "E_MF": means, "SE": se})


def detect_main_inflection(
    x: np.ndarray, y: np.ndarray, x_max_search: float = 4.0
) -> Tuple[float | None, float | None, np.ndarray, np.ndarray, np.ndarray]:
    """Detecta el punto de inflexión genuino mediante spline suavizado en malla uniforme.

    Evita falsos positivos provocados por saltos en el paso de la malla original.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]

    # Spline cúbico suavizado con tolerancia controlada (s proporcional a ruido MC^2)
    spline = UnivariateSpline(x, y, s=1e-6, k=3)
    x_u = np.linspace(x.min(), min(x.max(), x_max_search), 1000)
    y_u = spline(x_u)
    dy_u = spline.derivative(1)(x_u)
    ddy_u = spline.derivative(2)(x_u)

    # Buscar el cruce de segunda derivada donde la pendiente d/dgamma es máxima
    peak_idx = int(np.argmax(dy_u))
    if 2 < peak_idx < len(x_u) - 3:
        g_inf = float(x_u[peak_idx])
        y_inf = float(y_u[peak_idx])
    else:
        g_inf, y_inf = None, None

    return g_inf, y_inf, x_u, dy_u, ddy_u
