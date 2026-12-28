"""Genera figuras vectoriales de los resultados asintóticos exactos (sin tocar CSVs ni macros MC).

Salida en `compartido/generado/figuras/teoria/`:
  - fig_teoria_psi_c.pdf        : Familia gamma -> Psi(gamma, c) y cruce en c_crit, c=2.
  - fig_teoria_transicion_c.pdf : Salto de primer orden en gamma*(c) y ganancia sobre c*exp(-c).
  - fig_teoria_psi_c_poster.pdf        : Versión compacta con tipografía A1 para póster.
  - fig_teoria_transicion_c_poster.pdf : Panel doble de transición con tipografía A1 para póster.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_ipre")
logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize_scalar, brentq

UC_NAVY = "#002654"
UC_BLUE = "#2B5B84"
UC_SKY = "#4A7C9E"
UC_GOLD = "#9A7B2C"
UC_RED = "#8C2D2D"
UC_TEAL = "#1F6452"
UC_SLATE = "#52606D"


def psi(gamma: float, c: float) -> float:
    """Límite exacto Psi(gamma, c) = c(gamma-1) E_gamma(c(gamma-1)/gamma) para gamma > 1."""
    a = c * (gamma - 1.0) / gamma
    val, _ = quad(lambda w: (w ** (-gamma)) * np.exp(-a * w), 1.0, np.inf, limit=250)
    return c * (gamma - 1.0) * val


def max_psi(c: float) -> tuple[float, float]:
    """Devuelve (gamma_star, psi_max) en gamma in (1.01, 10)."""
    gs = np.linspace(1.02, 5.0, 120)
    vals = [psi(float(g), c) for g in gs]
    g0 = float(gs[int(np.argmax(vals))])
    res = minimize_scalar(
        lambda g: -psi(g, c),
        bounds=(max(1.01, g0 - 0.12), g0 + 0.12),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return float(res.x), float(-res.fun)


def find_c_crit() -> tuple[float, float]:
    c_crit = float(brentq(lambda c: max_psi(c)[1] - c * np.exp(-c), 1.615, 1.635, xtol=1e-5))
    g_crit, _ = max_psi(c_crit)
    return c_crit, g_crit


def set_style(poster: bool = False) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif", "Palatino"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 15.0 if poster else 10.2,
            "axes.titlesize": 15.0 if poster else 10.6,
            "xtick.labelsize": 12.8 if poster else 8.8,
            "ytick.labelsize": 12.8 if poster else 8.8,
            "legend.fontsize": 11.2 if poster else 7.9,
            "axes.linewidth": 1.0 if poster else 0.8,
            "grid.alpha": 0.16,
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_psi_plot(out_path: Path, c_crit: float, poster: bool = False) -> None:
    set_style(poster=poster)
    gammas = np.concatenate([np.linspace(1.03, 2.2, 55), np.linspace(2.25, 8.0, 45)])
    specs = [
        (1.20, UC_NAVY, "-", r"$c=1.20$ (monótono)"),
        (c_crit, UC_GOLD, "--", rf"$c_{{\mathrm{{crit}}}}\approx {c_crit:.3f}$"),
        (1.80, UC_TEAL, "-", r"$c=1.80$ (cruce local)"),
        (2.00, UC_SKY, "-", r"$c=2.00$ ($g''(1/\ell)=0$)"),
        (3.00, UC_RED, "-", r"$c=3.00$ (pico claro)"),
    ]
    if not poster:
        specs.append((6.00, "#6B46C1", "-", r"$c=6.00$ ($19.4\times$ unif.)"))

    fig, ax = plt.subplots(figsize=(9.4, 4.9) if poster else (6.6, 3.75))
    for c_val, color, ls, label in specs:
        ys = np.array([psi(float(g), c_val) for g in gammas])
        u = c_val * np.exp(-c_val)
        ax.plot(gammas, ys, color=color, ls=ls, lw=2.9 if poster else 2.0, label=label)
        ax.axhline(u, color=color, ls=":", lw=1.2 if poster else 0.9, alpha=0.55)

    # Anotar el cruce bajo ce^-c para c = 1.80 en el interior del dominio
    u18 = 1.80 * np.exp(-1.80)
    g_cross = float(brentq(lambda g: psi(g, 1.80) - u18, 4.0, 8.0, xtol=1e-5))
    ax.scatter([g_cross], [u18], color=UC_TEAL, s=42 if poster else 26, zorder=6)
    ax.annotate(
        r"cruce bajo $ce^{-c}$" + "\n" + rf"($c=1.80,\;\gamma\approx {g_cross:.2f}$)",
        xy=(g_cross, u18),
        xytext=(4.25, 0.215),
        arrowprops={"arrowstyle": "->", "color": UC_TEAL, "lw": 1.0 if poster else 0.8},
        fontsize=10.2 if poster else 7.4,
        color=UC_TEAL,
        bbox={"boxstyle": "square,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.6, "alpha": 0.94},
    )

    ax.set_xlabel(r"Parámetro de cola Pareto $\gamma$ ($\gamma > 1$)")
    ax.set_ylabel(r"$\Psi(\gamma, c) = \lim_{\ell\to\infty}\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$")
    ax.set_xlim(1.0, 8.0)
    ax.set_ylim(0.0, 0.385)
    legend_kwargs = {
        "loc": "lower right",
        "ncol": 2,
        "frameon": True,
        "facecolor": "white",
        "edgecolor": "#CBD5E1",
        "framealpha": 0.96,
        "fancybox": False,
    }
    if not poster:
        legend_kwargs["bbox_to_anchor"] = (0.99, 0.11)
    ax.legend(**legend_kwargs)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_transition_plot(
    out_path: Path, c_crit: float, g_crit: float, df_m_path: Path, poster: bool = False
) -> None:
    set_style(poster=poster)
    cs_sub = np.linspace(1.63, 6.0, 65)
    g_stars = []
    psi_maxs = []
    for c_val in cs_sub:
        gs, pm = max_psi(float(c_val))
        g_stars.append(gs)
        psi_maxs.append(pm)
    cs_all = np.linspace(0.2, 6.0, 120)
    u_all = cs_all * np.exp(-cs_all)

    # Puntos finitos de ell=100 desde CSV
    df_m = pd.read_csv(df_m_path)
    fin_c, fin_g, fin_e = [], [], []
    for m_val in sorted(df_m["m"].unique()):
        sub = df_m[df_m["m"] == m_val]
        rb = sub.loc[sub["E_MF"].idxmax()]
        if float(rb["gamma"]) < 11.8:
            fin_c.append(float(m_val) / float(sub["ell"].iloc[0]))
            fin_g.append(float(rb["gamma"]))
            fin_e.append(float(rb["E_MF"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.4) if poster else (7.0, 3.35))
    lw_main = 2.6 if poster else 2.0
    leg_fs = 8.9 if poster else 6.8
    ann_fs = 9.0 if poster else 6.8

    # Panel izquierdo: salto de primer orden en gamma*(c)
    ax1.plot(cs_sub, g_stars, color=UC_RED, lw=lw_main, label=r"$\gamma^*(c)$ ($\ell\to\infty$)")
    ax1.scatter(fin_c, fin_g, color=UC_NAVY, s=46 if poster else 30, zorder=5, label=r"MC ($\ell=100$)")
    ax1.axvline(c_crit, color=UC_GOLD, ls="--", lw=1.9 if poster else 1.4, label=rf"$c_{{\mathrm{{crit}}}}\approx {c_crit:.3f}$")
    ax1.axvline(2.0, color=UC_SKY, ls=":", lw=1.6 if poster else 1.2, label=r"$c=2$ (local)")
    ax1.scatter([c_crit], [g_crit], color=UC_GOLD, edgecolor=UC_NAVY, s=75 if poster else 55, zorder=6)
    ax1.annotate(
        r"salto desde $+\infty$" + "\n" + rf"$\gamma^*_{{\mathrm{{crit}}}}\approx {g_crit:.2f}$",
        xy=(c_crit, g_crit),
        xytext=(2.32, 1.56 if poster else 1.62),
        arrowprops={"arrowstyle": "->", "color": UC_NAVY, "lw": 1.1 if poster else 0.9},
        fontsize=ann_fs,
        color=UC_NAVY,
        bbox={"boxstyle": "square,pad=0.18", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.6},
    )
    ax1.text(0.90, 1.32, "Régimen\nmonótono\n($\\gamma^*=\\infty$)", ha="center", va="center", fontsize=9.8 if poster else 7.4, color=UC_SLATE)
    ax1.set_xlabel(r"Razón $c = m/\ell$")
    ax1.set_ylabel(r"Óptimo $\gamma^*(c)$")
    ax1.set_xlim(0.2, 6.0)
    ax1.set_ylim(0.6, 2.38)
    ax1.legend(loc="upper right", fontsize=leg_fs, frameon=True, facecolor="white", edgecolor="#CBD5E1", fancybox=False)

    # Panel derecho: max_gamma Psi(gamma, c) vs c*exp(-c)
    ax2.plot(cs_all, u_all, color=UC_SLATE, ls="--", lw=2.0 if poster else 1.5, label=r"Uniforme $ce^{-c}$")
    ax2.plot(cs_sub, psi_maxs, color=UC_RED, lw=lw_main, label=r"$\max_{\gamma>1}\Psi(\gamma,c)$")
    ax2.scatter(fin_c, fin_e, color=UC_NAVY, s=42 if poster else 26, zorder=5, label=r"MC ($\ell=100$)")
    ax2.axvline(c_crit, color=UC_GOLD, ls="--", lw=1.6 if poster else 1.2)
    ax2.set_xlabel(r"Razón $c = m/\ell$")
    ax2.set_ylabel(r"Tasa esperada")
    ax2.set_xlim(0.2, 6.0)
    ax2.set_ylim(0.0, 0.40)
    ax2.legend(
        loc="upper right",
        handlelength=1.4,
        borderpad=0.35,
        labelspacing=0.3,
        fontsize=8.6 if poster else 6.6,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fancybox=False,
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = root / "compartido" / "generado" / "figuras" / "teoria"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_m_path = root / "Esperanza-MF-Gamma" / "resultados_MF" / "tablas" / "03_curvas_gamma_por_m.csv"

    c_crit, g_crit = find_c_crit()
    make_psi_plot(out_dir / "fig_teoria_psi_c.pdf", c_crit, poster=False)
    make_psi_plot(out_dir / "fig_teoria_psi_c_poster.pdf", c_crit, poster=True)
    make_transition_plot(out_dir / "fig_teoria_transicion_c.pdf", c_crit, g_crit, df_m_path, poster=False)
    make_transition_plot(out_dir / "fig_teoria_transicion_c_poster.pdf", c_crit, g_crit, df_m_path, poster=True)
    print(f"[teoria] c_crit={c_crit:.5f}, g_crit={g_crit:.5f} -> {out_dir}")


if __name__ == "__main__":
    main()
