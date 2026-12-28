"""Exportador automático Python -> LaTeX (figuras vectoriales, tablas booktabs y macros).

Lee los CSVs de `resultados_MF/tablas/` y `config_simulacion.json`, y genera en
`../compartido/generado/` todos los insumos para el Informe de Cierre IPre y el Póster A1:
  - datos_resultados.tex            (macros numéricas auto-actualizadas)
  - tablas/tabla_curva_principal.tex
  - tablas/tabla_regimenes_m.tex
  - tablas/tabla_resumen_poster.tex
  - figuras/informe/*.pdf           (PDFs vectoriales con tipografía de artículo)
  - figuras/poster/*.pdf            (PDFs vectoriales con tipografía de póster A1)
  - manifest.json                   (hashes y trazabilidad)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_ipre")
logging.getLogger("fontTools.ttLib.tables._h_e_a_d").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from modelo_mf import detect_main_inflection, uniform_reference

# Paleta institucional sobria (alto contraste, sin estridencia)
UC_NAVY = "#002654"
UC_BLUE = "#2B5B84"
UC_GOLD = "#9A7B2C"
UC_RED = "#8C2D2D"
UC_TEAL = "#1F6452"
UC_SLATE = "#52606D"
UC_LIGHT = "#EEF2F6"


def configure_style(profile: str) -> None:
    """Configura estilos tipográficos editoriales (serif sobrio) para informe y póster."""
    if profile == "poster":
        rc = {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif", "Palatino"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 15.5,
            "axes.titlesize": 15.5,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 11.8,
            "legend.title_fontsize": 12.2,
            "axes.linewidth": 1.0,
            "lines.linewidth": 2.4,
            "grid.alpha": 0.16,
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    else:
        rc = {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "DejaVu Serif", "Palatino"],
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.labelsize": 10.8,
            "axes.titlesize": 11.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.4,
            "legend.title_fontsize": 8.8,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.9,
            "grid.alpha": 0.16,
            "grid.linewidth": 0.5,
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    plt.rcParams.update(rc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def fmt_int_tex(val: int) -> str:
    r"""Formatea enteros en español técnico con espacio fino (\,): 250\,000."""
    return f"{int(val):,}".replace(",", r"\,")


def nearest_row(df: pd.DataFrame, col: str, target: float) -> pd.Series:
    idx = (df[col] - target).abs().idxmin()
    return df.loc[idx]


def export_figures_for_profile(
    profile: str,
    out_dir: Path,
    df_main: pd.DataFrame,
    df_m: pd.DataFrame,
    df_ell: pd.DataFrame,
    df_gm: pd.DataFrame,
    df_focus_m: pd.DataFrame,
    df_focus_ell: pd.DataFrame,
    df_summary: pd.DataFrame,
    g_inf: float | None,
    y_inf: float | None,
) -> list[Path]:
    configure_style(profile)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    is_poster = profile == "poster"
    ell_main = int(df_main["ell"].iloc[0])
    m_main = int(df_main["m"].iloc[0])
    u_main = uniform_reference(ell_main, m_main)

    # ------------------------------------------------------------------
    # FIG 1: Curva principal gamma -> E_gamma[MF_hat(S)]
    # ------------------------------------------------------------------
    figsize1 = (9.4, 5.2) if is_poster else (6.6, 3.85)
    fig, ax = plt.subplots(figsize=figsize1)
    x = df_main["gamma"].to_numpy(dtype=float)
    y = df_main["E_MF"].to_numpy(dtype=float)
    order = np.argsort(x)
    x, y = x[order], y[order]

    ax.axvspan(x.min(), 4.0, color=UC_LIGHT, alpha=0.85, zorder=0, label=r"Transición rápida ($\gamma \leq 4$)")
    ax.plot(x, y, color=UC_NAVY, lw=3.0 if is_poster else 2.2, zorder=3, label="Estimación Monte Carlo")
    ax.axhline(
        u_main,
        color=UC_SLATE,
        ls="--",
        lw=2.0 if is_poster else 1.5,
        zorder=2,
        label=rf"Referencia uniforme ($\mu_{{\mathrm{{unif}}}} = {u_main:.4f}$)",
    )

    # Puntos enteros limpios (sin ruido visual)
    key_gammas = [1, 2, 3, 4, 6, 10] if is_poster else [1, 2, 3, 4, 6, 8, 10]
    kx = np.array(key_gammas, dtype=float)
    ky = np.interp(kx, x, y)
    ax.scatter(
        kx,
        ky,
        s=75 if is_poster else 38,
        color=UC_RED,
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        label=r"Valores enteros de $\gamma$",
    )
    offsets = {1: (10, -12), 2: (8, -14), 3: (0, -17), 4: (2, -18), 6: (0, -17), 8: (0, -17), 10: (0, -17)}
    for gx, gy in zip(kx, ky):
        dx, dy = offsets.get(int(gx), (0, -18))
        ax.annotate(
            f"{int(gx)}",
            (gx, gy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            fontsize=11.5 if is_poster else 8.2,
            fontweight="bold",
            color=UC_RED,
        )

    if g_inf is not None and y_inf is not None:
        ax.scatter(
            [g_inf],
            [y_inf],
            marker="D",
            s=95 if is_poster else 52,
            color=UC_GOLD,
            edgecolor=UC_NAVY,
            linewidth=1.0,
            zorder=6,
            label=rf"Inflexión ($\gamma \approx {g_inf:.2f}$)",
        )

    ax.set_xlabel(r"Parámetro de cola Pareto $\gamma$")
    ax.set_ylabel(r"$\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$")
    ax.set_xlim(0, 30.5)
    ax.set_ylim(0, u_main * 1.11)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fancybox=False,
    )
    fig.tight_layout()
    p1 = out_dir / "fig01_curva_gamma.pdf"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # ------------------------------------------------------------------
    # FIG 2: Curvas en gamma para distintos m (ell fijo) -> revela pico interior m >> ell
    # ------------------------------------------------------------------
    figsize2 = (9.4, 5.4) if is_poster else (6.6, 4.0)
    fig, ax = plt.subplots(figsize=figsize2)
    m_sel = [20, 40, 80, 120, 250, 400, 650, 1000] if is_poster else sorted(df_m["m"].unique())
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(m_sel)))
    for col, m_val in zip(colors, m_sel):
        g = df_m[df_m["m"] == m_val].sort_values("gamma")
        lw = (3.2 if m_val in (120, 400, 1000) else 2.2) if is_poster else (2.3 if m_val in (120, 400, 1000) else 1.5)
        ax.plot(g["gamma"], g["E_MF"], color=col, lw=lw, label=rf"$m={int(m_val)}$")

    # Anotar el pico interior para m = 1000
    g1000 = df_m[df_m["m"] == 1000].sort_values("gamma")
    if not g1000.empty:
        r_pk = g1000.loc[g1000["E_MF"].idxmax()]
        ax.scatter([r_pk["gamma"]], [r_pk["E_MF"]], color=UC_RED, s=70 if is_poster else 36, zorder=6)
        ax.annotate(
            rf"$m=1000$: $\gamma^* \approx {r_pk['gamma']:.2f}$, $\mathbb{{E}}_{{\gamma^*}}[\widehat{{\mathrm{{MF}}}}(S)] \approx {r_pk['E_MF']:.3f}$",
            xy=(r_pk["gamma"], r_pk["E_MF"]),
            xytext=(3.7, 0.122),
            arrowprops={"arrowstyle": "->", "color": UC_RED, "lw": 1.3 if is_poster else 1.0, "connectionstyle": "arc3,rad=-0.10"},
            fontsize=11.5 if is_poster else 8.2,
            color=UC_RED,
            bbox={"boxstyle": "square,pad=0.22", "facecolor": "white", "alpha": 0.94, "edgecolor": "#CBD5E1", "lw": 0.6},
        )

    ax.set_xlabel(r"Parámetro de cola Pareto $\gamma$")
    ax.set_ylabel(r"$\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 0.39)
    ax.legend(
        title=rf"Tamaño muestral $m$ ($\ell={int(df_m['ell'].iloc[0])}$)",
        ncol=4 if is_poster else 4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24 if is_poster else 1.25),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fancybox=False,
    )
    fig.tight_layout()
    p2 = out_dir / "fig02_curvas_por_m.pdf"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # ------------------------------------------------------------------
    # FIG 3: Curvas en gamma para distintos ell (m fijo) - solo informe o ambos
    # ------------------------------------------------------------------
    if not is_poster:
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        ell_sel = sorted(df_ell["ell"].unique())
        colors = plt.cm.plasma(np.linspace(0.08, 0.90, len(ell_sel)))
        for col, e_val in zip(colors, ell_sel):
            g = df_ell[df_ell["ell"] == e_val].sort_values("gamma")
            ax.plot(g["gamma"], g["E_MF"], color=col, lw=1.7, label=rf"$\ell={int(e_val)}$")
        ax.set_xlabel(r"Parámetro de cola Pareto $\gamma$")
        ax.set_ylabel(r"$\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$")
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 0.39)
        ax.legend(
            title=rf"Tamaño del soporte $\ell$ ($m={int(df_ell['m'].iloc[0])}$)",
            ncol=4,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.25),
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            framealpha=0.96,
            fancybox=False,
        )
        fig.tight_layout()
        p3 = out_dir / "fig03_curvas_por_ell.pdf"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        generated.append(p3)

    # ------------------------------------------------------------------
    # FIG 4: Contorno (gamma, m) con ell fijo + curva óptima gamma*(m)
    # ------------------------------------------------------------------
    if not is_poster:
        piv_gm = df_gm.pivot(index="m", columns="gamma", values="E_MF").sort_index().sort_index(axis=1)
        X, Y = np.meshgrid(piv_gm.columns.to_numpy(dtype=float), piv_gm.index.to_numpy(dtype=float))
        Z = piv_gm.to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        cf = ax.contourf(X, Y, Z, levels=22, cmap="viridis")
        cs = ax.contour(X, Y, Z, levels=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35], colors="white", linewidths=0.7, alpha=0.8)
        ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.2f")
        cbar = fig.colorbar(cf, ax=ax, pad=0.02)
        cbar.set_label(r"$\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$")
        ax.axhline(int(df_gm["ell"].iloc[0]), color=UC_GOLD, ls="--", lw=1.4, label=rf"$m = \ell = {int(df_gm['ell'].iloc[0])}$")
        ax.set_yscale("log")
        ax.set_xlabel(r"Parámetro de cola Pareto $\gamma$")
        ax.set_ylabel(r"Tamaño muestral $m$")
        ax.legend(
            loc="upper right",
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            framealpha=0.95,
            fancybox=False,
        )
        fig.tight_layout()
        p4 = out_dir / "fig04_contorno_gamma_m.pdf"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        generated.append(p4)

    # ------------------------------------------------------------------
    # FIG 5: Máximo esperado de E_gamma[MF_hat(S)] en el plano (m, ell)
    # ------------------------------------------------------------------
    piv_emax = df_summary.pivot(index="ell", columns="m", values="E_MF_max").sort_index().sort_index(axis=1)
    piv_gmax = df_summary.pivot(index="ell", columns="m", values="gamma_max").sort_index().sort_index(axis=1)
    Xg, Yg = np.meshgrid(piv_emax.columns.to_numpy(dtype=float), piv_emax.index.to_numpy(dtype=float))
    Z_emax = piv_emax.to_numpy(dtype=float)
    Z_gmax = piv_gmax.to_numpy(dtype=float)
    gamma_upper = float(df_summary["gamma_max"].max())

    figsize5 = (9.4, 5.8) if is_poster else (6.6, 4.35)
    fig, ax = plt.subplots(figsize=figsize5)
    cf = ax.contourf(Xg, Yg, Z_emax, levels=22, cmap="viridis")
    cs = ax.contour(
        Xg, Yg, Z_emax,
        levels=[0.08, 0.16, 0.24, 0.30, 0.36],
        colors="white",
        linewidths=1.0 if is_poster else 0.7,
        alpha=0.85,
    )
    manual_locs = [
        (13, 180),
        (55, 290),
        (140, 480),
        (240, 560),
        (450, 620),
        (850, 680),
        (320, 145),
        (450, 105),
        (180, 21),
        (620, 10),
    ]
    ax.clabel(cs, inline=True, fontsize=11 if is_poster else 8, fmt="%.2f", manual=manual_locs)
    cbar = fig.colorbar(cf, ax=ax, pad=0.02)
    cbar.set_label(r"$\max_\gamma\, \mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$")

    # Diagonal m = ell y anotaciones de los 3 regímenes
    diag = np.geomspace(max(Xg.min(), Yg.min()), min(Xg.max(), Yg.max()), 100)
    ax.plot(diag, diag, color=UC_GOLD, ls="--", lw=2.4 if is_poster else 1.6, label=r"Diagonal $m = \ell$")

    fs_ann = 12.2 if is_poster else 8.5
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Tamaño muestral $m$")
    ax.set_ylabel(r"Tamaño del soporte $\ell$")
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.92,
        fancybox=False,
    )
    fig.tight_layout()
    fig.canvas.draw()
    p0, p1 = ax.transData.transform([(10, 10), (1000, 1000)])
    diag_angle = float(np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])))

    ax.text(7.0, 1450, r"$m \ll \ell$" + "\ncobertura limitada", color="white", fontsize=fs_ann, fontweight="bold", ha="left", va="top")
    ax.text(65, 85, r"$m \approx \ell$ (franja máxima)", color=UC_NAVY, fontsize=fs_ann, rotation=diag_angle,
            ha="center", va="center",
            bbox={"boxstyle": "square,pad=0.18", "facecolor": "white", "alpha": 0.90, "edgecolor": "none"})
    ax.text(1680, 17, r"$m \gg \ell$" + "\ndominan repeticiones", color="white", fontsize=fs_ann, fontweight="bold", ha="right", va="center")

    fig.tight_layout()
    p5 = out_dir / "fig05_maximo_E_MF_m_ell.pdf"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    generated.append(p5)

    # ------------------------------------------------------------------
    # FIG 6: gamma*(m, ell) distinguiendo explícitamente régimen monótono (censurado) vs óptimo finito
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=figsize5)
    # Enmascarar región donde gamma_max toca el techo de la grilla (régimen monótono -> uniforme)
    is_monotone = Z_gmax >= (gamma_upper - 0.15)
    Z_finite = np.ma.masked_where(is_monotone, Z_gmax)

    # Fondo suave para el régimen monótono uniforme con achurado discreto
    ax.set_facecolor("#F4F7FA")
    with plt.rc_context({"hatch.color": "#94A3B8", "hatch.linewidth": 0.7}):
        ax.contourf(
            Xg, Yg, is_monotone.astype(float),
            levels=[0.5, 1.5],
            colors=["#EBF1F6"],
            hatches=["//"],
            alpha=0.95,
        )

    bounds = [0.3, 0.5, 0.7, 0.9, 1.15, 1.45, 1.85, 2.5, 4.0, 7.0, 11.5]
    cmap_fin = plt.cm.magma_r
    norm_fin = BoundaryNorm(bounds, cmap_fin.N)
    pm = ax.pcolormesh(Xg, Yg, Z_finite, cmap=cmap_fin, norm=norm_fin, shading="nearest")
    cbar = fig.colorbar(pm, ax=ax, pad=0.02, ticks=[0.5, 0.9, 1.45, 2.5, 4.0, 7.0, 11.5])
    cbar.set_label(r"$\gamma^*(m,\ell)$ óptimo finito")

    ax.plot(diag, diag, color=UC_NAVY, ls="--", lw=2.5 if is_poster else 1.7)
    ax.text(
        13, 380,
        "Régimen monótono\n" + r"($\gamma^* \to \infty$, uniforme)",
        color=UC_NAVY,
        fontsize=fs_ann,
        ha="left",
        va="top",
        bbox={"boxstyle": "square,pad=0.25", "facecolor": "white", "alpha": 0.94, "edgecolor": "#94A3B8", "lw": 0.7},
    )
    fin_vals = Z_finite.compressed()
    ax.text(
        1450, 11,
        "Óptimo interior finito\n" + rf"($\gamma^* \in [{fin_vals.min():.2f},\,{fin_vals.max():.1f}]$)",
        color=UC_NAVY,
        fontsize=fs_ann,
        ha="right",
        va="bottom",
        bbox={"boxstyle": "square,pad=0.25", "facecolor": "white", "alpha": 0.94, "edgecolor": "#94A3B8", "lw": 0.7},
    )

    handles = [
        Patch(facecolor="#EBF1F6", edgecolor="#94A3B8", hatch="//", label=r"Sin máximo finito ($\gamma^* \to \infty$)"),
        plt.Line2D([0], [0], color=UC_NAVY, ls="--", lw=2.2, label=r"Diagonal $m = \ell$"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fancybox=False,
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Tamaño muestral $m$")
    ax.set_ylabel(r"Tamaño del soporte $\ell$")
    fig.tight_layout()
    p6 = out_dir / "fig06_gamma_optimo_m_ell.pdf"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    generated.append(p6)

    # ------------------------------------------------------------------
    # FIG 7: Panel doble de cortes por gamma entero vs m y vs ell (informe)
    # ------------------------------------------------------------------
    if not is_poster:
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
        gammas_plot = [1.0, 2.0, 3.0, 4.0, 6.0, 10.0]
        pal = [UC_RED, UC_GOLD, UC_TEAL, UC_BLUE, UC_NAVY, "#6B46C1"]

        for col, gv in zip(pal, gammas_plot):
            dm = df_focus_m[np.isclose(df_focus_m["gamma"], gv)].sort_values("m")
            de = df_focus_ell[np.isclose(df_focus_ell["gamma"], gv)].sort_values("ell")
            axes[0].plot(dm["m"], dm["E_MF"], color=col, lw=1.7, label=rf"$\gamma={int(gv)}$")
            axes[1].plot(de["ell"], de["E_MF"], color=col, lw=1.7, label=rf"$\gamma={int(gv)}$")

        axes[0].axvline(int(df_focus_m["ell"].iloc[0]), color=UC_SLATE, ls=":", lw=1.1)
        axes[1].axvline(int(df_focus_ell["m"].iloc[0]), color=UC_SLATE, ls=":", lw=1.1)
        axes[0].set_xscale("log")
        axes[1].set_xscale("log")
        axes[0].set_xlabel(rf"Tamaño muestral $m$ ($\ell={int(df_focus_m['ell'].iloc[0])}$)")
        axes[1].set_xlabel(rf"Tamaño del soporte $\ell$ ($m={int(df_focus_ell['m'].iloc[0])}$)")
        axes[0].set_ylabel(r"$\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$")
        axes[0].set_ylim(0, 0.39)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=6,
            bbox_to_anchor=(0.5, 1.07),
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            fancybox=False,
        )
        fig.tight_layout()
        p7 = out_dir / "fig07_cortes_enteros_m_ell.pdf"
        fig.savefig(p7, bbox_inches="tight")
        plt.close(fig)
        generated.append(p7)

    return generated


def write_macros_and_tables(
    gen_dir: Path,
    cfg: dict,
    df_main: pd.DataFrame,
    df_m: pd.DataFrame,
    df_summary: pd.DataFrame,
    g_inf: float | None,
    y_inf: float | None,
) -> list[Path]:
    tables_out = gen_dir / "tablas"
    tables_out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    ell_main = int(df_main["ell"].iloc[0])
    m_main = int(df_main["m"].iloc[0])
    u_main = uniform_reference(ell_main, m_main)
    has_se = "SE" in df_main.columns

    # Extraer hitos clave de la curva principal
    milestones = {}
    for g_val in [0.15, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 30.0]:
        r = nearest_row(df_main, "gamma", g_val)
        milestones[g_val] = (float(r["E_MF"]), float(r["SE"]) if has_se else None)

    # Extraer hitos de regímenes por m (ell fijo)
    ell_m = int(df_m["ell"].iloc[0])
    regime_rows = []
    for m_val in [20, 40, 80, 120, 250, 400, 650, 1000]:
        sub = df_m[df_m["m"] == m_val]
        if sub.empty:
            continue
        r_best = sub.loc[sub["E_MF"].idxmax()]
        g_max_grid = float(sub["gamma"].max())
        u_val = uniform_reference(ell_m, m_val)
        is_bound = float(r_best["gamma"]) >= g_max_grid - 0.15
        regime_rows.append(
            {
                "m": m_val,
                "ratio": m_val / ell_m,
                "u_val": u_val,
                "gamma_star": float(r_best["gamma"]),
                "is_bound": is_bound,
                "e_max": float(r_best["E_MF"]),
                "gain_abs": float(r_best["E_MF"]) - u_val,
                "gain_ratio": (float(r_best["E_MF"]) / u_val) if u_val > 1e-12 else float("inf"),
            }
        )

    # Estadísticas globales de la grilla (m, ell)
    n_cells = len(df_summary)
    g_upper = float(df_summary["gamma_max"].max())
    n_mono = int((df_summary["gamma_max"] >= g_upper - 0.15).sum())
    pct_mono = 100.0 * n_mono / max(n_cells, 1)
    r_glob = df_summary.loc[df_summary["E_MF_max"].idxmax()]

    # Buscar fila m=1000 y m=400 para macros destacadas
    reg_by_m = {r["m"]: r for r in regime_rows}
    r400 = reg_by_m.get(400)
    r1000 = reg_by_m.get(1000)

    # ------------------------------------------------------------------
    # 1. datos_resultados.tex (macros numéricas para Informe y Póster)
    # ------------------------------------------------------------------
    macros_lines = [
        "% ======================================================================",
        "% ARCHIVO AUTOGENERADO POR Esperanza-MF-Gamma/src/exportar_latex.py",
        "% NO EDITAR A MANO: cualquier cambio en la simulación lo sobrescribe.",
        "% ======================================================================",
        rf"\newcommand{{\SimSeed}}{{{cfg['seed']}}}",
        rf"\newcommand{{\MFixed}}{{{m_main}}}",
        rf"\newcommand{{\EllFixed}}{{{ell_main}}}",
        rf"\newcommand{{\RatioMEll}}{{{m_main / ell_main:.2f}}}",
        rf"\newcommand{{\NRepMain}}{{{fmt_int_tex(cfg['curva_principal']['n_rep'])}}}",
        rf"\newcommand{{\ChunkMain}}{{{fmt_int_tex(cfg['curva_principal']['chunk_size'])}}}",
        rf"\newcommand{{\NRepGridGeneral}}{{{fmt_int_tex(cfg['grilla_general']['n_rep'])}}}",
        rf"\newcommand{{\UniformRef}}{{{u_main:.4f}}}",
        rf"\newcommand{{\UniformRefSix}}{{{u_main:.6f}}}",
        rf"\newcommand{{\UniformLimitAsymp}}{{{math.exp(-1):.4f}}}",
        rf"\newcommand{{\GammaInflexion}}{{{g_inf:.2f}}}" if g_inf is not None else r"\newcommand{\GammaInflexion}{N/A}",
        rf"\newcommand{{\EMFInflexion}}{{{y_inf:.4f}}}" if y_inf is not None else r"\newcommand{\EMFInflexion}{N/A}",
        rf"\newcommand{{\EMFGammaCeroQuince}}{{{milestones[0.15][0]:.4f}}}",
        rf"\newcommand{{\EMFGammaUno}}{{{milestones[1.0][0]:.4f}}}",
        rf"\newcommand{{\PctUnifGammaUno}}{{{100.0 * milestones[1.0][0] / u_main:.1f}}}",
        rf"\newcommand{{\EMFGammaDos}}{{{milestones[2.0][0]:.4f}}}",
        rf"\newcommand{{\PctUnifGammaDos}}{{{100.0 * milestones[2.0][0] / u_main:.1f}}}",
        rf"\newcommand{{\EMFGammaTres}}{{{milestones[3.0][0]:.4f}}}",
        rf"\newcommand{{\PctUnifGammaTres}}{{{100.0 * milestones[3.0][0] / u_main:.1f}}}",
        rf"\newcommand{{\EMFGammaCuatro}}{{{milestones[4.0][0]:.4f}}}",
        rf"\newcommand{{\PctUnifGammaCuatro}}{{{100.0 * milestones[4.0][0] / u_main:.1f}}}",
        rf"\newcommand{{\EMFGammaSeis}}{{{milestones[6.0][0]:.4f}}}",
        rf"\newcommand{{\PctUnifGammaSeis}}{{{100.0 * milestones[6.0][0] / u_main:.1f}}}",
        rf"\newcommand{{\EMFGammaDiez}}{{{milestones[10.0][0]:.4f}}}",
        rf"\newcommand{{\PctUnifGammaDiez}}{{{100.0 * milestones[10.0][0] / u_main:.1f}}}",
        rf"\newcommand{{\EMFGammaTreinta}}{{{milestones[30.0][0]:.4f}}}",
        rf"\newcommand{{\PctUnifGammaTreinta}}{{{100.0 * milestones[30.0][0] / u_main:.2f}}}",
        rf"\newcommand{{\GridNCells}}{{{fmt_int_tex(n_cells)}}}",
        rf"\newcommand{{\GridNMonotone}}{{{fmt_int_tex(n_mono)}}}",
        rf"\newcommand{{\GridPctMonotone}}{{{pct_mono:.1f}}}",
        rf"\newcommand{{\GridPctFinite}}{{{100.0 - pct_mono:.1f}}}",
        rf"\newcommand{{\GridGammaUpper}}{{{g_upper:.1f}}}",
        rf"\newcommand{{\GridGlobalMaxEMF}}{{{float(r_glob['E_MF_max']):.4f}}}",
        rf"\newcommand{{\GridGlobalMaxEll}}{{{int(r_glob['ell'])}}}",
        rf"\newcommand{{\GridGlobalMaxM}}{{{int(r_glob['m'])}}}",
    ]
    if r400:
        macros_lines += [
            rf"\newcommand{{\RegCuatrocientosGamma}}{{{r400['gamma_star']:.2f}}}",
            rf"\newcommand{{\RegCuatrocientosEMF}}{{{r400['e_max']:.4f}}}",
            rf"\newcommand{{\RegCuatrocientosUnif}}{{{r400['u_val']:.4f}}}",
            rf"\newcommand{{\RegCuatrocientosFactor}}{{{r400['gain_ratio']:.1f}}}",
        ]
    if r1000:
        macros_lines += [
            rf"\newcommand{{\RegMilGamma}}{{{r1000['gamma_star']:.2f}}}",
            rf"\newcommand{{\RegMilEMF}}{{{r1000['e_max']:.4f}}}",
            rf"\newcommand{{\RegMilUnif}}{{{r1000['u_val']:.4f}}}",
            rf"\newcommand{{\RegMilFactor}}{{{r1000['gain_ratio']:.0f}}}",
        ]

    p_macros = gen_dir / "datos_resultados.tex"
    p_macros.write_text("\n".join(macros_lines) + "\n", encoding="utf-8")
    written.append(p_macros)

    # ------------------------------------------------------------------
    # 2. tablas/tabla_curva_principal.tex (para Informe)
    # ------------------------------------------------------------------
    t1_lines = [
        "% Autogenerado por exportar_latex.py",
        r"\begin{tabular}{@{}rrrr@{}}",
        r"\toprule",
        r"$\gamma$ & $\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$ & $\%$ de $\mu_{\mathrm{unif}}$ & Brecha $\mu_{\mathrm{unif}} - \mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$ \\",
        r"\midrule",
    ]
    for g_val in [0.15, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 30.0]:
        val, _ = milestones[g_val]
        pct = 100.0 * val / u_main
        gap = u_main - val
        g_str = f"{g_val:.2f}" if g_val < 1 else f"{g_val:.0f}"
        t1_lines.append(f"${g_str}$ & ${val:.4f}$ & ${pct:.2f}\\,\\%$ & ${gap:.4f}$ \\\\")
    t1_lines += [
        r"\midrule",
        rf"Uniforme ($\gamma \to \infty$) & ${u_main:.4f}$ & $100.00\,\%$ & $0.0000$ \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    p_t1 = tables_out / "tabla_curva_principal.tex"
    p_t1.write_text("\n".join(t1_lines) + "\n", encoding="utf-8")
    written.append(p_t1)

    # ------------------------------------------------------------------
    # 3. tablas/tabla_regimenes_m.tex (para Informe)
    # ------------------------------------------------------------------
    t2_lines = [
        "% Autogenerado por exportar_latex.py",
        r"\begin{tabular}{@{}rrrcrr@{}}",
        r"\toprule",
        r"$m$ & $m/\ell$ & $\mu_{\mathrm{unif}}(m,\ell)$ & $\gamma^*$ estimado & $\max_\gamma \mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$ & Ganancia sobre uniforme \\",
        r"\midrule",
    ]
    for r in regime_rows:
        g_txt = r"$\to\infty$ (monótono)" if r["is_bound"] else f"${r['gamma_star']:.2f}$"
        gain_txt = (
            f"$+{r['gain_abs']:.4f}$ (${r['gain_ratio']:.1f}\\times$)"
            if (not r["is_bound"] and r["gain_abs"] > 0.001)
            else r"$\approx 0$ (límite unif.)"
        )
        t2_lines.append(
            f"${r['m']}$ & ${r['ratio']:.2f}$ & ${r['u_val']:.4f}$ & {g_txt} & ${r['e_max']:.4f}$ & {gain_txt} \\\\"
        )
    t2_lines += [
        r"\bottomrule",
        r"\end{tabular}",
    ]
    p_t2 = tables_out / "tabla_regimenes_m.tex"
    p_t2.write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
    written.append(p_t2)

    # ------------------------------------------------------------------
    # 4. tablas/tabla_resumen_poster.tex (compacta para Póster A1)
    # ------------------------------------------------------------------
    t3_lines = [
        "% Autogenerado por exportar_latex.py",
        r"\begin{tabular}{@{}rrrr@{}}",
        r"\toprule",
        r"$\gamma$ & $\mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$ & $\% \,\mu_{\mathrm{unif}}$ & Régimen \\",
        r"\midrule",
    ]
    poster_tags = [
        (0.5, "Colas muy pesadas"),
        (1.0, "Transición activa"),
        (2.0, "Crecimiento rápido"),
        (4.0, "Cercano a uniforme"),
        (10.0, "Meseta asintótica"),
    ]
    for g_val, tag in poster_tags:
        val, _ = milestones[g_val]
        pct = 100.0 * val / u_main
        g_str = f"{g_val:.1f}" if g_val < 1 else f"{g_val:.0f}"
        t3_lines.append(f"${g_str}$ & ${val:.4f}$ & ${pct:.1f}\\,\\%$ & {tag} \\\\")
    t3_lines += [
        r"\midrule",
        rf"$\infty$ & ${u_main:.4f}$ & $100.0\,\%$ & Referencia uniforme \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    p_t3 = tables_out / "tabla_resumen_poster.tex"
    p_t3.write_text("\n".join(t3_lines) + "\n", encoding="utf-8")
    written.append(p_t3)

    # ------------------------------------------------------------------
    # 5. tablas/tabla_regimenes_poster.tex (compacta para Col. 3 Póster A1)
    # ------------------------------------------------------------------
    t4_lines = [
        "% Autogenerado por exportar_latex.py",
        r"\begin{tabular}{@{}rrrrrr@{}}",
        r"\toprule",
        r"$c$ & $\mu_{\mathrm{unif}}$ & $\gamma^*$ & $\max_\gamma \mathbb{E}_\gamma[\widehat{\mathrm{MF}}(S)]$ & Factor & $\mathbb{E}_{\gamma^*}[\widehat{\mathrm{MF}}_{\mathrm{GT}}(S)]$ \\",
        r"\midrule",
    ]
    for r in regime_rows:
        if r["m"] not in (120, 250, 400, 650, 1000):
            continue
        g_txt = r"$\infty$" if r["is_bound"] else f"${r['gamma_star']:.2f}$"
        fac_txt = r"$1.0\times$" if r["is_bound"] else f"${r['gain_ratio']:.1f}\\times$" if r["gain_ratio"] < 100 else f"${r['gain_ratio']:.0f}\\times$"
        gt_val = r["e_max"] / r["ratio"]
        t4_lines.append(
            f"${r['ratio']:.2f}$ & ${r['u_val']:.4f}$ & {g_txt} & ${r['e_max']:.4f}$ & {fac_txt} & ${gt_val:.4f}$ \\\\"
        )
    t4_lines += [
        r"\bottomrule",
        r"\end{tabular}",
    ]
    p_t4 = tables_out / "tabla_regimenes_poster.tex"
    p_t4.write_text("\n".join(t4_lines) + "\n", encoding="utf-8")
    written.append(p_t4)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta resultados Python a artefactos LaTeX.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config_simulacion.json",
    )
    args = parser.parse_args()

    base_dir = args.config.resolve().parent
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    tables_in = base_dir / "resultados_MF" / "tablas"
    gen_dir = (base_dir / cfg["export_latex_dir"]).resolve()
    gen_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = {
        "main": tables_in / "01_curva_gamma_n_m_ell_fijos.csv",
        "curves_m": tables_in / "03_curvas_gamma_por_m.csv",
        "curves_ell": tables_in / "04_curvas_gamma_por_ell.csv",
        "grid_gm": tables_in / "05_grilla_gamma_m_ell_fijo.csv",
        "focus_m": tables_in / "08_enfoque_enteros_gamma_vs_m.csv",
        "focus_ell": tables_in / "09_enfoque_enteros_gamma_vs_ell.csv",
        "summary_all": tables_in / "11_resumen_gamma_max_por_m_ell.csv",
    }
    for key, path in csv_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Falta tabla de simulación requerida ({key}): {path}")

    df_main = pd.read_csv(csv_paths["main"])
    df_m = pd.read_csv(csv_paths["curves_m"])
    df_ell = pd.read_csv(csv_paths["curves_ell"])
    df_gm = pd.read_csv(csv_paths["grid_gm"])
    df_focus_m = pd.read_csv(csv_paths["focus_m"])
    df_focus_ell = pd.read_csv(csv_paths["focus_ell"])
    df_summary = pd.read_csv(csv_paths["summary_all"])

    g_inf, y_inf, _, _, _ = detect_main_inflection(
        df_main["gamma"].to_numpy(), df_main["E_MF"].to_numpy()
    )

    figs_informe = export_figures_for_profile(
        "informe",
        gen_dir / "figuras" / "informe",
        df_main, df_m, df_ell, df_gm, df_focus_m, df_focus_ell, df_summary,
        g_inf, y_inf,
    )
    figs_poster = export_figures_for_profile(
        "poster",
        gen_dir / "figuras" / "poster",
        df_main, df_m, df_ell, df_gm, df_focus_m, df_focus_ell, df_summary,
        g_inf, y_inf,
    )
    tex_files = write_macros_and_tables(gen_dir, cfg, df_main, df_m, df_summary, g_inf, y_inf)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": cfg["seed"],
        "main_curve": {
            "ell": int(df_main["ell"].iloc[0]),
            "m": int(df_main["m"].iloc[0]),
            "inflection_gamma": g_inf,
            "inflection_E_MF": y_inf,
        },
        "input_hashes": {k: sha256_file(p) for k, p in csv_paths.items()},
        "outputs": [str(p.relative_to(gen_dir)) for p in [*tex_files, *figs_informe, *figs_poster]],
    }
    (gen_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[export] Generados {len(manifest['outputs'])} artefactos LaTeX en {gen_dir}")


if __name__ == "__main__":
    main()
