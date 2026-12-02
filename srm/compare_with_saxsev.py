#!/usr/bin/env python3
"""Run SAXSEV (unchanged) and srm.py on the same data and compare the results.

  python compare_with_saxsev.py SAXSEV_SRC_DIR OUT_DIR [--data-dir DIR]

SAXSEV_SRC_DIR is the folder with res_vfdf.py, percept_criteria.py, ... of SAXSEV. Its code is
imported as is; only three numpy aliases removed from recent numpy are restored
(asscalar, mat, trapz), and the settings module `config` is replaced by the defaults of
SAXSEV's setup.py (it reads saxsm.ini otherwise). The iterative mode of SAXSEV lives in the
Tk window class of fbrowser.py; its steps are reproduced here line by line from
FileBrowser.calc_strfactor_and_reduce_intensity_from_vfdf, Run and average.

For every data set the same q, I, S, Rg grid, shape, anisometry and alpha grid go to both
programs. Results: OUT_DIR/report.json and OUT_DIR/<case>_alpha.tsv.
"""
import argparse
import contextlib
import copy
import glob
import io
import json
import os
import sys
import tempfile
import time
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srm  # noqa: E402

ALPHA = {"lg_min": -10.0, "lg_max": 11.0, "n": 41}            # SAXSEV setup.py default


def load_saxsev(src):
    if not hasattr(np, "asscalar"):
        np.asscalar = lambda a: a.item()
    if not hasattr(np, "mat"):
        np.mat = np.asmatrix
    if not hasattr(np, "trapz"):
        np.trapz = np.trapezoid
    cfg = types.ModuleType("config")
    cfg.options = {"default_alpha_start": ALPHA["lg_min"], "default_alpha_end": ALPHA["lg_max"],
                   "default_alpha_num": ALPHA["n"], "default_alpha_base": 10, "vfdf_dir_pref": "logExp"}
    t = srm.COMMON_METHOD["total"]                          # = SAXSEV setup.py pc_a, pc_c, pc_w
    cfg.pc_a, cfg.pc_c, cfg.pc_w = dict(t["a"]), dict(t["c"]), dict(t["w"])
    cfg.paths = {}
    cfg.shapes = ["", "ellipsoid", "paralellipiped", "cilindr"]
    sys.modules["config"] = cfg
    sys.path.insert(0, src)
    import percept_criteria
    import res_vfdf
    import sp_intens
    import sp_vrija_no_volumeComplex_2N200723 as vrij
    return types.SimpleNamespace(res_vfdf=res_vfdf, pc=percept_criteria, teor=sp_intens, vrij=vrij)


@contextlib.contextmanager
def quiet_in(folder):
    """chdir to folder and silence SAXSEV's prints."""
    old = os.getcwd()
    os.chdir(folder)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        os.chdir(old)


def saxsev_scan(S, q, I, sigma, rg, shape, eps, work):
    """SAXSEV: VFDF.restore_<shape> for the alpha grid, then PerceptCriteria in the result folder."""
    meth = {"ell": "restore_ell", "cil": "restore_cil", "par": "restore_par"}[shape]
    sub = {"ell": "ellipsoid", "cil": "cilindr", "par": "paralellipiped"}[shape]
    t0 = time.time()
    with quiet_in(work):
        v = S.res_vfdf.VFDF(I, q, rg, sigma)
        rows = getattr(v, meth)(eps)
    folder = os.path.join(work, f"logExp_{sub}_{eps}")
    with quiet_in(folder):
        pc = S.pc.PerceptCriteria().get_pc_dict()
        files = sorted(glob.glob("vfdf*.txt"), key=lambda p: float(os.path.basename(p).split("_")[1]))
        f = np.array([np.loadtxt(p)[:, 1] for p in files])
    rows = np.array(rows, dtype=float)
    return {"alpha": rows[:, 0], "phi": rows[:, 1], "phi0": rows[:, 2], "x": rows[:, 3],
            "f": f, "pc": {k: np.array(v, dtype=float) for k, v in pc.items()},
            "K": np.asarray(v.k_matrix), "seconds": time.time() - t0}


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(all="ignore"):
        return np.abs(a - b) / np.maximum(np.abs(b), 1e-300)


def compare_case(S, name, q, J, sigma, rg, shape, eps, out_dir, fdist=None):
    """One data set: SRM part and criteria."""
    work = tempfile.mkdtemp(prefix=f"saxsev_{name}_")
    sx = saxsev_scan(S, q, J, sigma, rg, shape, eps, work)
    alphas = srm.alpha_grid(ALPHA)
    assert np.allclose(sx["alpha"], alphas, rtol=1e-12)
    t0 = time.time()
    K = srm.kernel(q, rg, shape, eps)
    Om = srm.omega(rg)
    res = srm.scan(K, J, sigma, Om, alphas)
    crit = srm.criteria(res, rg, J, sigma, criteria_phi="rms")
    crit_ms = srm.criteria(res, rg, J, sigma, criteria_phi="mean_square")
    tot = srm.total(crit, srm.COMMON_METHOD["total"])
    mine_sec = time.time() - t0
    rel_ok = res["reliable"]
    r = {"points": int(q.size), "nodes": int(rg.size), "rg": [float(rg[0]), float(rg[-1])],
         "shape": shape, "eps": eps, "reliable_alpha": int(rel_ok.sum()),
         "seconds_saxsev": round(sx["seconds"], 1), "seconds_srm": round(mine_sec, 2)}
    kd = rel(sx["K"], K)
    r["K_max_rel_diff"] = float(np.nanmax(kd))
    big = K > 1e-6 * K.max()
    r["K_max_rel_diff_where_K>1e-6max"] = float(np.nanmax(kd[big]))
    for key in ("phi", "phi0", "x"):
        d = rel(sx[key], res[key])
        r[f"{key}_max_rel_diff_reliable"] = float(np.nanmax(d[rel_ok]))
        r[f"{key}_max_rel_diff_all"] = float(np.nanmax(d))
    df = np.array([float(srm.norm(rg, a - b) / srm.norm(rg, b)) for a, b in zip(sx["f"], res["f"])])
    r["f_max_rel_diff_reliable"] = float(np.max(df[rel_ok]))
    # criteria: SAXSEV gives them from the second alpha on
    pc = sx["pc"]
    a_pc = pc["ALPHA"]
    idx = np.searchsorted(alphas, a_pc)
    cmp = {}
    for k in srm.CRITERIA:
        d = rel(pc[k], crit[k][idx])
        m = rel_ok[idx] & np.isfinite(d)
        d2 = rel(pc[k], crit_ms[k][idx])
        m2 = rel_ok[idx] & np.isfinite(d2)
        cmp[k] = {"max_rel_diff_reliable": float(np.max(d[m])) if m.any() else None,
                  "median_rel_diff_reliable": float(np.median(d[m])) if m.any() else None,
                  "median_rel_diff_reliable_mean_square": float(np.median(d2[m2])) if m2.any() else None}
    r["criteria"] = cmp
    # IMPMIN: SAXSEV value against (9) of [2]
    n = q.size
    root = np.sqrt(sx["phi"] * n / (n - 1))                 # fi passed to check_impmin
    root0 = np.sqrt(sx["phi0"] * n / (n - 1))
    imp_s = pc["IMPMIN"]
    imp_p = (res["phi0"] - res["phi"]) / res["phi"]
    imp_p_s = (sx["phi0"] - sx["phi"]) / sx["phi"]          # (9) from SAXSEV's own Phi, Phi+
    sel = rel_ok[idx]
    rms_imp = (np.sqrt(sx["phi0"]) - np.sqrt(sx["phi"])) / np.sqrt(sx["phi"])      # (9), Phi read as RMS
    rel_rms = rel(imp_s / root[idx], rms_imp[idx])
    nz = sel & (np.abs(rms_imp[idx]) > 1e-12)
    disc_s = pc["DISCRP"]
    disc_rms = np.sqrt(np.abs(root[idx] ** 2 - np.min(root) ** 2))            # (6), RMS, Phi0 = min
    tests = {
        "(9) with Phi as RMS == IMPMIN_saxsev / fi": float(np.max(rel_rms[nz])) if nz.any() else None,
        "srm IMPMIN (rms) vs IMPMIN_saxsev / fi": float(np.max(rel(imp_s / root[idx], crit["IMPMIN"][idx])[nz])) if nz.any() else None,
        "DISCRP_saxsev == sqrt|fi^2 - min fi^2| (= (6) with RMS, N-1)": float(np.max(rel(disc_s, disc_rms)[sel])),
        "IMPMIN_saxsev = sqrt(Phi+') - sqrt(Phi')": float(np.max(rel(imp_s, root0[idx] - root[idx])[sel])),
        "(9) == IMPMIN_saxsev / fi (fi = sqrt(Phi'))": float(np.max(rel(imp_s / root[idx], imp_p_s[idx])[sel])),
        "(9) == IMPMIN_saxsev / fi0 (fi0 = sqrt(Phi+'))": float(np.max(rel(imp_s / root0[idx], imp_p_s[idx])[sel])),
        "(9) == IMPMIN_saxsev / Phi": float(np.max(rel(imp_s / sx["phi"][idx], imp_p_s[idx])[sel])),
        "(9) == IMPMIN_saxsev / Phi+": float(np.max(rel(imp_s / sx["phi0"][idx], imp_p_s[idx])[sel])),
        "(9) == (fi0^2 - fi^2) / fi^2": float(np.max(rel((root0[idx] ** 2 - root[idx] ** 2) / root[idx] ** 2,
                                                         imp_p_s[idx])[sel])),
        "srm (9) vs (9) from SAXSEV Phi, Phi+": float(np.max(rel(imp_p[idx], imp_p_s[idx])[sel])),
    }
    ratio = (imp_p_s[idx] / (imp_s / root[idx]))[sel]
    r["impmin_tests_max_rel_diff"] = tests
    r["impmin_ratio_(9)_to_saxsev_over_fi"] = {"min": float(np.min(ratio)), "max": float(np.max(ratio)),
                                              "1+sqrt(Phi+/Phi) min": float(np.min(1 + np.sqrt(sx["phi0"][idx][sel] / sx["phi"][idx][sel]))),
                                              "1+sqrt(Phi+/Phi) max": float(np.max(1 + np.sqrt(sx["phi0"][idx][sel] / sx["phi"][idx][sel])))}
    # alpha chosen by TOTAL
    ok = rel_ok & np.isfinite(tot)
    i_mine = int(np.flatnonzero(ok)[np.argmax(tot[ok])]) if ok.any() else None
    i_sax = int(idx[np.nanargmax(pc["TOTAL"])])
    r["alpha_TOTAL_saxsev"] = float(alphas[i_sax])
    r["alpha_TOTAL_srm"] = float(alphas[i_mine]) if i_mine is not None else None
    i_reg, why = srm.choose_region(res, srm.COMMON_METHOD["region"])
    r["alpha_region_srm"] = float(alphas[i_reg]) if i_reg is not None else why
    if fdist is not None:
        ft = fdist(rg)
        for tag, i in (("saxsev_TOTAL", i_sax), ("srm_TOTAL", i_mine), ("srm_region", i_reg)):
            if i is not None:
                r[f"delta_32_{tag}"] = srm.relative_difference(rg, ft, np.maximum(res["f"][i], 0.0))
    table = np.column_stack([alphas, rel_ok, res["phi"], sx["phi"], res["phi0"], sx["phi0"], res["x"], sx["x"],
                             np.r_[np.nan, imp_s] if idx[0] == 1 else imp_s, imp_p, tot,
                             np.r_[np.nan, pc["TOTAL"]] if idx[0] == 1 else pc["TOTAL"]])
    np.savetxt(os.path.join(out_dir, f"{name}_alpha.tsv"), table, delimiter="\t", fmt="%.10g",
               header="alpha\treliable\tPhi_srm\tPhi_saxsev\tPhi+_srm\tPhi+_saxsev\tX_srm\tX_saxsev\t"
                      "IMPMIN_saxsev\tIMPMIN_srm(9)\tTOTAL_srm\tTOTAL_saxsev")
    return r, sx, res


def saxsev_iterations(S, q, I_src, rg, alpha, phi, n_runs, n_iter, n_avg, work):
    """SAXSEV's iterative mode: RunLoop = n_runs x (Run of n_iter iterations, then average of
    the last n_avg). Zero iteration: the solution of the source curve at alpha.
    Every step follows fbrowser.py (calc_strfactor_and_reduce_intensity_from_vfdf)."""
    vr, teor = S.vrij, S.teor
    history = []
    deltas = []

    def restore(intens):
        with quiet_in(work):
            v = S.res_vfdf.VFDF(intens, q, rg, np.sqrt(intens), alpha)
            v.restore_ell(1.0)
        f_files = glob.glob(os.path.join(work, "logExp_ellipsoid_1.0", "vfdf*.txt"))
        return np.loadtxt(f_files[0])                     # 9 columns, see res_vfdf.py line 157

    def reduce(vfdf_matrix):
        vr.NDF = vfdf_matrix[:, 7]
        vr.vector_rg = vfdf_matrix[:, 6]
        vr.RMIN, vr.RMAX = np.min(vr.vector_rg), np.max(vr.vector_rg)
        vr.norm = np.trapz(vr.NDF, vr.vector_rg)
        teor.NDF, teor.vector_rg = vr.NDF, vr.vector_rg
        teor.RMIN, teor.RMAX = vr.RMIN, vr.RMAX
        iteor = np.array([teor.full_intens(qq) for qq in q])
        vr.NC = phi
        vr.c = np.pi * vr.NC / (6.0 * vr.get_Vmean())
        vrija = np.array([vr.sum_intens_vrija(qq) for qq in q])
        sf = vrija / iteor
        sf = sf / np.mean(sf[-5:])
        sf = np.where(sf <= 0, 1.0, sf)
        return I_src / sf, sf

    m = restore(I_src)
    history.append(m)
    I_red, sf = reduce(m)
    for run_no in range(n_runs):
        for _ in range(n_iter):
            m = restore(I_red)
            deltas.append(float(srm.norm(rg, m[:, 3] - history[-1][:, 3]) / srm.norm(rg, history[-1][:, 3])))
            history.append(m)
            I_red, sf = reduce(m)
        if n_avg:
            avg = np.mean(history[-n_avg:], axis=0)
            I_red, sf = reduce(avg)
    return history[-1], sf, deltas


def iterative_case(S, name, preset, out_dir, alpha=None, n_runs=1, n_iter=40, n_avg=0):
    q, J, sigma, fdist = srm.load_data(preset["data"])
    m = preset["method"]
    rg = srm.rg_grid(q, m["grid"])
    K, Om = srm.kernel(q, rg, "ell", 1.0), srm.omega(rg)
    alphas = srm.alpha_grid(ALPHA)
    if alpha is None:
        res = srm.scan(K, J, sigma, Om, alphas)
        crit = srm.criteria(res, rg, J, sigma)
        tot = srm.total(crit, srm.COMMON_METHOD["total"])
        ok = res["reliable"] & np.isfinite(tot)
        alpha = float(alphas[np.flatnonzero(ok)[np.argmax(tot[ok])]])
    work = tempfile.mkdtemp(prefix=f"saxsev_iter_{name}_")
    t0 = time.time()
    m_sax, sf_sax, d_sax = saxsev_iterations(S, q, J, rg, alpha, preset["iterate"]["phi"], n_runs, n_iter,
                                             n_avg, work)
    t_sax = time.time() - t0
    it = dict(preset["iterate"], n_iter=n_runs * n_iter, average_every=n_avg if n_avg else 0, tol=0)
    # srm iterates with errors S/S(q); for the comparison also with SAXSEV's sqrt(I_iter)
    t0 = time.time()
    f_mine, sf_mine, steps = srm.iterate(q, J, sigma, K, Om, rg, alpha, it)
    t_mine = time.time() - t0
    # the same with SAXSEV's errors sqrt(I_iter): isolates that choice
    f_sqrt, sf_sqrt, steps_sqrt = srm.iterate(q, J, sigma, K, Om, rg, alpha, dict(it, errors="sqrt"))
    ft = fdist(rg)
    f0 = np.maximum(srm.solve(K, J, sigma, Om, alpha)[0], 0.0)
    r = {"alpha": alpha, "phi": preset["iterate"]["phi"], "iterations": n_runs * n_iter, "average_every": n_avg,
         "seconds_saxsev": round(t_sax, 1), "seconds_srm": round(t_mine, 1),
         "delta_true_before_iterations": srm.relative_difference(rg, ft, f0, False),
         "delta_true_saxsev": srm.relative_difference(rg, ft, m_sax[:, 3], False),
         "delta_true_srm": srm.relative_difference(rg, ft, f_mine, False),
         "delta_saxsev_vs_srm": srm.relative_difference(rg, f_mine, m_sax[:, 3], False),
         "last_step_delta_saxsev": d_sax[-1] if d_sax else None,
         "last_step_delta_srm": steps[-1]["delta"] if steps else None,
         "structure_factor_max_rel_diff": float(np.max(rel(sf_sax, sf_mine))),
         "srm_errors_sqrt": {"delta_true": srm.relative_difference(rg, ft, f_sqrt, False),
                             "delta_vs_saxsev": srm.relative_difference(rg, f_sqrt, m_sax[:, 3], False),
                             "structure_factor_max_rel_diff_vs_saxsev": float(np.max(rel(sf_sax, sf_sqrt))),
                             "last_step_delta": steps_sqrt[-1]["delta"] if steps_sqrt else None}}
    # structure factor of the true distribution: srm vs SAXSEV formulas on the same f
    sf_true_mine = srm.structure_factor(q, rg, ft, preset["iterate"]["phi"])
    r["true_S(q)_at_q_min_srm"] = float(sf_true_mine[0])
    np.savetxt(os.path.join(out_dir, f"{name}_iterations.tsv"),
               np.c_[rg, ft / np.sum(srm.quad_coefficients(rg) * ft), m_sax[:, 3] / np.sum(srm.quad_coefficients(rg) * m_sax[:, 3]),
                     f_mine / np.sum(srm.quad_coefficients(rg) * f_mine)],
               delimiter="\t", fmt="%.10g", header="Rg\tf_true\tf_saxsev\tf_srm (unit area)")
    np.savetxt(os.path.join(out_dir, f"{name}_structure_factor.tsv"), np.c_[q, sf_sax, sf_mine, sf_true_mine],
               delimiter="\t", fmt="%.10g", header="q\tS_saxsev\tS_srm\tS_srm_of_true_f")
    r["deltas_saxsev"] = d_sax
    r["deltas_srm"] = [s["delta"] for s in steps]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("saxsev_src")
    ap.add_argument("out")
    ap.add_argument("--data", action="append", default=[], metavar="NAME=FILE",
                    help="measured curves (q in nm^-1, I) for the 'experiment' cases")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    S = load_saxsev(os.path.abspath(args.saxsev_src))
    report = {}
    only = set(filter(None, args.only.split(",")))
    grid_model = {"rg_min": 0.5, "rg_max": 50.0, "M": 50, "kind": "log", "k_min": 0.5, "k_max": 1.5}
    # S: "data" = sqrt(|J|), what SAXSEV uses when no errors are given (and always in its criteria);
    # "model" = sqrt(I) of the noise-free model, (31), supplied to both programs.
    cases = [("ks2012", "ks2012", "ell", 1.0, "data", {}),
             ("ks2012-exact", "ks2012-exact", "ell", 1.0, "data", {}),
             ("ks2012-S-supplied", "ks2012", "ell", 1.0, "model", {}),
             ("ks2012-ell2", "ks2012-ell2", "ell", 2.0, "data", {}),
             ("ks2012-cil05", "ks2012-cil05", "cil", 0.5, "data", {}),
             ("ks2012-par-small", "ks2012", "par", 1.0, "data", {"N": 40, "shape": "par"})]
    for name, preset_name, shape, eps, smode, change in cases:
        if only and name not in only:
            continue
        p = copy.deepcopy(srm.PRESETS[preset_name])
        p["data"].update(change)
        q, J, sigma, fdist = srm.load_data(p["data"])
        if smode == "data":
            sigma = np.sqrt(np.abs(J))
        rg = srm.rg_grid(q, dict(grid_model, M=20) if shape == "par" else grid_model)
        try:
            report[name], _, _ = compare_case(S, name, q, J, sigma, rg, shape, eps, args.out, fdist)
        except Exception as e:                                   # noqa: BLE001
            report[name] = {"error": f"{type(e).__name__}: {e}"}
        print(name, json.dumps(report[name], default=float)[:600], flush=True)
    for item in args.data:
        name, path = item.split("=", 1)
        if only and name not in only:
            continue
        a = np.loadtxt(path)
        q, J = a[:, 0], a[:, 1]
        sigma = np.sqrt(np.abs(J))
        rg = srm.rg_grid(q, dict(grid_model, rg_min=None, rg_max=None))
        report[name], _, _ = compare_case(S, name, q, J, sigma, rg, "ell", 1.0, args.out)
        print(name, json.dumps(report[name], default=float)[:600], flush=True)
    for name, preset_name, n_runs, n_iter, n_avg in (("iter-phi03", "ks2022-phi03", 1, 30, 0),
                                                     ("iter-phi04", "ks2022-phi04", 5, 4, 4)):
        if only and name not in only:
            continue
        p = copy.deepcopy(srm.PRESETS[preset_name])
        p["method"]["grid"] = dict(grid_model)
        report[name] = iterative_case(S, name, p, args.out, n_runs=n_runs, n_iter=n_iter, n_avg=n_avg)
        print(name, json.dumps({k: v for k, v in report[name].items() if not k.startswith("deltas")}, default=float),
              flush=True)
    with open(os.path.join(args.out, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
