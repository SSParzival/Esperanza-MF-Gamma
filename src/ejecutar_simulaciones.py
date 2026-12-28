"""Ejecutor headless y determinista de simulaciones Monte Carlo para E_gamma[MF_hat(S)].

Lee `config_simulacion.json`, guarda tablas CSV (con E_MF y SE) en `resultados_MF/tablas/`
y actualiza `resultados_MF/indice_archivos_generados.csv`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modelo_mf import (
    child_rng,
    estimate_e_mf_many_m_stats,
    estimate_e_mf_stats,
)


def run_curva_principal(cfg: dict, tables_dir: Path, scale: float) -> None:
    p = cfg["curva_principal"]
    ell, m = int(p["ell"]), int(p["m"])
    n_rep = max(1000, int(round(p["n_rep"] * scale)))
    chunk = min(int(p["chunk_size"]), n_rep)
    gamma_focus = np.array(cfg["gamma_focus"], dtype=float)

    gamma_grid = np.unique(
        np.round(
            np.concatenate(
                [
                    np.linspace(0.15, 1.00, 36),
                    np.linspace(1.00, 4.00, 91),
                    np.linspace(4.00, 10.00, 121),
                    np.linspace(10.00, 30.00, 81),
                    gamma_focus,
                ]
            ),
            6,
        )
    )
    rng = child_rng(cfg["seed"], 101)
    rows = []
    for g in gamma_grid:
        mean, se = estimate_e_mf_stats(g, ell, m, n_rep=n_rep, chunk_size=chunk, rng=rng)
        rows.append({"ell": ell, "m": m, "gamma": float(g), "E_MF": mean, "SE": se})

    df = pd.DataFrame(rows).sort_values("gamma").reset_index(drop=True)
    df.to_csv(tables_dir / "01_curva_gamma_n_m_ell_fijos.csv", index=False)


def run_curvas_m(cfg: dict, tables_dir: Path, scale: float) -> None:
    p = cfg["curvas_m"]
    ell = int(p["ell"])
    m_vals = [int(v) for v in p["m_values"]]
    n_rep = max(1000, int(round(p["n_rep"] * scale)))
    chunk = min(int(p["chunk_size"]), n_rep)
    gamma_focus = np.array(cfg["gamma_focus"], dtype=float)
    gamma_grid = np.unique(np.concatenate([np.linspace(0.2, 12.0, 120), gamma_focus]))

    rng = child_rng(cfg["seed"], 102)
    parts = []
    for g in gamma_grid:
        tmp = estimate_e_mf_many_m_stats(g, ell, m_vals, n_rep=n_rep, chunk_size=chunk, rng=rng)
        tmp["gamma"] = float(g)
        tmp["ell"] = ell
        parts.append(tmp[["ell", "m", "gamma", "E_MF", "SE"]])

    pd.concat(parts, ignore_index=True).to_csv(
        tables_dir / "03_curvas_gamma_por_m.csv", index=False
    )


def run_curvas_ell(cfg: dict, tables_dir: Path, scale: float) -> None:
    p = cfg["curvas_ell"]
    m = int(p["m"])
    ell_vals = [int(v) for v in p["ell_values"]]
    n_rep = max(1000, int(round(p["n_rep"] * scale)))
    chunk = min(int(p["chunk_size"]), n_rep)
    gamma_focus = np.array(cfg["gamma_focus"], dtype=float)
    gamma_grid = np.unique(np.concatenate([np.linspace(0.2, 12.0, 120), gamma_focus]))

    rng = child_rng(cfg["seed"], 103)
    rows = []
    for ell in ell_vals:
        for g in gamma_grid:
            mean, se = estimate_e_mf_stats(g, ell, m, n_rep=n_rep, chunk_size=chunk, rng=rng)
            rows.append({"ell": ell, "m": m, "gamma": float(g), "E_MF": mean, "SE": se})
    pd.DataFrame(rows).to_csv(tables_dir / "04_curvas_gamma_por_ell.csv", index=False)


def run_grilla_gamma_m(cfg: dict, tables_dir: Path, scale: float) -> None:
    p = cfg["grilla_gamma_m"]
    ell = int(p["ell"])
    n_rep = max(1000, int(round(p["n_rep"] * scale)))
    chunk = min(int(p["chunk_size"]), n_rep)
    gamma_focus = np.array(cfg["gamma_focus"], dtype=float)
    gamma_vals = np.unique(
        np.concatenate([np.linspace(p["gamma_min"], p["gamma_max"], p["gamma_points"]), gamma_focus])
    )
    m_vals = np.unique(np.round(np.geomspace(p["m_min"], p["m_max"], p["m_points"])).astype(int))

    rng = child_rng(cfg["seed"], 104)
    parts = []
    for g in gamma_vals:
        tmp = estimate_e_mf_many_m_stats(g, ell, m_vals, n_rep=n_rep, chunk_size=chunk, rng=rng)
        tmp["gamma"] = float(g)
        tmp["ell"] = ell
        parts.append(tmp[["ell", "m", "gamma", "E_MF", "SE"]])

    df = pd.concat(parts, ignore_index=True)
    df.to_csv(tables_dir / "05_grilla_gamma_m_ell_fijo.csv", index=False)
    argmax_df = (
        df.loc[df.groupby("m")["E_MF"].idxmax(), ["m", "gamma", "E_MF", "SE"]]
        .sort_values("m")
        .reset_index(drop=True)
    )
    argmax_df.to_csv(tables_dir / "06_gamma_maximizador_por_m.csv", index=False)


def run_grilla_general(cfg: dict, tables_dir: Path, scale: float) -> None:
    p = cfg["grilla_general"]
    n_rep = max(1000, int(round(p["n_rep"] * scale)))
    chunk = min(int(p["chunk_size"]), n_rep)
    gamma_focus = np.array(cfg["gamma_focus"], dtype=float)
    gamma_vals = np.unique(
        np.concatenate([np.linspace(p["gamma_min"], p["gamma_max"], p["gamma_points"]), gamma_focus])
    )
    m_vals = np.unique(np.round(np.geomspace(p["m_min"], p["m_max"], p["m_points"])).astype(int))
    ell_vals = np.unique(
        np.round(np.geomspace(p["ell_min"], p["ell_max"], p["ell_points"])).astype(int)
    )

    rng = child_rng(cfg["seed"], 105)
    parts = []
    for ell in ell_vals:
        for g in gamma_vals:
            tmp = estimate_e_mf_many_m_stats(
                g, int(ell), m_vals, n_rep=n_rep, chunk_size=chunk, rng=rng
            )
            tmp["gamma"] = float(g)
            tmp["ell"] = int(ell)
            parts.append(tmp[["ell", "m", "gamma", "E_MF", "SE"]])

    df_all = pd.concat(parts, ignore_index=True)
    df_all.to_csv(tables_dir / "10_grilla_general_gamma_m_ell.csv", index=False)

    idx_max = df_all.groupby(["ell", "m"])["E_MF"].idxmax()
    summary = (
        df_all.loc[idx_max, ["ell", "m", "gamma", "E_MF", "SE"]]
        .rename(columns={"gamma": "gamma_max", "E_MF": "E_MF_max"})
        .sort_values(["ell", "m"])
        .reset_index(drop=True)
    )
    summary.to_csv(tables_dir / "11_resumen_gamma_max_por_m_ell.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulación Monte Carlo E_gamma[MF_hat(S)]")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config_simulacion.json",
    )
    parser.add_argument(
        "--only",
        choices=["curva_principal", "curvas_m", "curvas_ell", "grilla_gamma_m", "grilla_general", "all"],
        default="all",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Reduce n_rep al 4%% para pruebas rápidas de propagación",
    )
    args = parser.parse_args()

    base_dir = args.config.resolve().parent
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    tables_dir = base_dir / "resultados_MF" / "tablas"
    tables_dir.mkdir(parents=True, exist_ok=True)
    scale = 0.04 if args.fast else 1.0

    jobs = {
        "curva_principal": run_curva_principal,
        "curvas_m": run_curvas_m,
        "curvas_ell": run_curvas_ell,
        "grilla_gamma_m": run_grilla_gamma_m,
        "grilla_general": run_grilla_general,
    }
    selected = list(jobs.keys()) if args.only == "all" else [args.only]
    for name in selected:
        print(f"[sim] Ejecutando {name} (scale={scale})...")
        jobs[name](cfg, tables_dir, scale)
    print("[sim] Completado.")


if __name__ == "__main__":
    main()
