"""Recompute the paper's numbers from results/ and compare each one with the printed value.

    python analysis/check_paper.py              # everything (a few seconds)
    python analysis/check_paper.py --fast       # skip the per-pair files
    python analysis/check_paper.py --table      # also print the error table by task as LaTeX rows

Needs pandas, numpy and scipy. No GPU, no model and no SAE is loaded. Every line shows the recomputed value, the
value in the paper and OK or DIFF; the exit code is 1 if anything differs by more than rounding.

The effective step: the effect of an SAE patch of size p is predicted by the direct effect at gamma_w * p. At the
natural step (p = 1) predicted capture is g(gamma_w) / g(1), where g is the direct response.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import spearmanr

RES = Path(__file__).resolve().parent.parent / "results"
KEY = ["model", "task", "layer", "sae"]
STEPS = [.05, .1, .15, .2, .25, .35, .5, .6, .75, 1., 1.25, 1.5, 2.]
PATH = ["0.1", "0.3", "0.5", "0.7", "0.9"]                 # where the gradient is taken along the direct patch
NATURAL = ["country_capital", "number_agreement"]
GROUPS = {"gemma2": "three", "gemma3": "three", "qwen": "three"}   # the three smaller models; other sets keep their name
ORDER = ["three", "gemma9", "suite", "natural"]
bad = []


def check(what, value, paper, unit=""):
    """paper is a string, so that its number of decimals sets the tolerance."""
    decimals = len(paper.split(".")[1]) if "." in paper else 0
    ok = abs(float(value) - float(paper)) <= .5 * 10 ** -decimals + 1e-6
    bad.extend([] if ok else [what])
    print(f"  {'OK  ' if ok else 'DIFF'} {what:<74}{float(value):>10.3f}   paper {paper}{unit}")


def section(title):
    print(f"\n{title}")


def curve(p, y):
    """Monotone cubic through the measured steps and the origin."""
    return PchipInterpolator(np.r_[0, p], np.r_[0, y])


def from_cells(cells, gain, steps=STEPS):
    """Absolute error in points of g(gain) / g(1), with g measured at `steps` only; nan if the gain is out of range."""
    out = []
    for r in cells.itertuples():
        x = getattr(r, gain)
        g = curve(steps, [getattr(r, f"effect_U_{round(100 * p)}") for p in steps])
        out.append(100 * abs(g(x) / g(1) - r.cap_100) if x <= max(steps) else np.nan)
    return np.array(out)


def left_out(df, columns, target):
    """Mean error in points of a fitted line that never sees the (model, task, layer) it is tested on."""
    X = np.column_stack([np.ones(len(df))] + [df[c] for c in columns]); y = 100 * df[target].to_numpy()
    group = df.groupby(["model", "task", "layer"]).ngroup().to_numpy(); pred = np.zeros(len(y))
    for k in np.unique(group):
        m = group == k
        pred[m] = X[m] @ np.linalg.lstsq(X[~m], y[~m], rcond=None)[0]
    return np.abs(pred - y).mean()


def load():
    d = dict(layer=pd.read_csv(RES / "layer_sweep.csv"), first=pd.read_csv(RES / "step_sweep.csv").query("public_sae"),
             second=pd.read_csv(RES / "second_sweep/cells.csv"), steps=pd.read_csv(RES / "second_sweep/steps.csv"),
             ext=pd.read_csv(RES / "extended_sweep/cells.csv"), settings=pd.read_csv(RES / "extended_sweep/settings.csv"),
             saes=pd.read_csv(RES / "saes.csv"))
    d["new"] = d["ext"][d["ext"].set.isin(["gemma9", "suite", "natural"])]
    for k in ("ext", "settings"):
        d[k] = d[k].assign(group=d[k].set.replace(GROUPS))
    return d


# ---------------------------------------------------------------- main text

def sec_what_gets_lost(d):
    section("Section 4 and Appendix B: what the 800 measurements are")
    sweeps = [("layer sweep", d["layer"], "246", "37"), ("first step sweep", d["first"], "223", "17"),
              ("second step sweep", d["second"], "157", "23"), ("extended sweep, new", d["new"], "159", "26")]
    for name, t, below, low in sweeps:
        check(f"{name}: settings below 100% (of {len(t)})", (t.cap_100 < 1).sum(), below)
        check(f"{name}: lowest capture", 100 * t.cap_100.min(), low, "%")
    cap = pd.concat([t[KEY + ["cap_100"]] for _, t, _, _ in sweeps])
    check("measurements", len(cap), "800")
    check("below 100%", (cap.cap_100 < 1).sum(), "785")
    for q, v in ((.05, "48"), (.25, "68"), (.5, "80"), (.75, "89"), (.95, "98")):
        check(f"capture, quantile {q}", 100 * cap.cap_100.quantile(q), v, "%")
    s = d["saes"].fillna("")                                # the same SAE can have different names in two sweeps
    file = {(r.model, r.layer, r.sae): (r.repo, r.file, r.saebench_arch) for r in s.itertuples()}
    settings = {(r.model, r.task, r.layer, file[r.model, r.layer, r.sae]) for r in cap.itertuples()}
    check("distinct settings (model, task, layer, released file)", len(settings), "668")
    suite = d["first"][d["first"].sae.str.contains("_sb_(?:topk|batchtopk|jumprelu|matryoshka)_.*l040$")]
    for width, v in (("4k", "61"), ("16k", "70"), ("65k", "76")):
        check(f"four architectures, about 40 latents, width {width}", 100 * suite[suite.sae.str.contains(f"_{width}_")].cap_100.mean(), v, "%")
    check("distinct public SAEs", len({(m, l, f) for m, _, l, f in settings}), "154")
    top = cap[cap.cap_100 >= 1].cap_100
    check("at or above 100%: between 100% and 102%", (top < 1.0205).sum(), "9")
    over = d["settings"].query("task == 'number_agreement' and obs > 1")
    check("number agreement above 100%: largest miss of the effective step", 100 * (over.rule - over.obs).abs().max(), "0.5")
    check("number agreement above 100%: smallest weighted gain", over.gain_effect_weighted.min(), "1.05")

    fam = lambda t: t.assign(family=np.where(t.model == "gemma-2-2b", np.where(t.sae.str.contains("65k"), "65k", "16k"),
                                             t.sae.str.replace(r".*_", "", regex=True)))
    rows = []
    for _, t in (("layer", fam(d["layer"])), ("second", fam(d["second"]))):
        for k, g in t.groupby(["model", "task", "family"]):
            direct = g.sort_values("layer").effect_U_100.to_numpy(); sae = direct * g.sort_values("layer").cap_100.to_numpy()
            rows.append((*k, direct.argmax() != sae.argmax(), 100 * (1 - direct[sae.argmax()] / direct.max()),
                         direct.argmin() != sae.argmin(), 100 * direct[sae.argmin()] / direct.max()))
    p = pd.DataFrame(rows, columns=["model", "task", "family", "top_differs", "cost", "low_differs", "direct_there"])
    check("layer profiles", len(p), "44"); check("distinct profiles", len(p.drop_duplicates(["model", "task", "family"])), "32")
    check("profiles whose strongest layer differs", p.top_differs.sum(), "23")
    check("  cost of following the SAE, median", p.cost.median(), "0.3", "%"); check("  cost, largest", p.cost.max(), "16", "%")
    check("profiles whose weakest layer differs", p.low_differs.sum(), "21")
    check("  direct effect there, share of its peak (median)", p[p.low_differs].direct_there.median(), "88", "%")


def sec_predicting(d):
    section("Section 5 and Table 'rule': the second step sweep (160 settings)")
    c = d["second"]
    check("correlation of FVU and capture", np.corrcoef(c.fvu_task, c.cap_100)[0, 1], "-0.55")
    check("FVU line, held-out settings", left_out(c, ["fvu_task"], "cap_100"), "9.4")
    check("FVU and active latents, held-out settings", left_out(c, ["fvu_task", "l0_task"], "cap_100"), "9.5")
    check("guessing the average", left_out(c, [], "cap_100"), "11.3")
    check("plain gain", 100 * (c.gain - c.cap_100).abs().mean(), "5.0")
    check("g(plain gain)", from_cells(c, "gain").mean(), "3.8")
    check("weighted gain", 100 * (c.gain_effect_weighted - c.cap_100).abs().mean(), "3.3")
    e = from_cells(c, "gain_effect_weighted")
    check("effective step", e.mean(), "0.6"); check("effective step, largest error", e.max(), "4.5")
    for m, v in (("qwen3-1.7b", "0.6"), ("gemma-3-1b", "0.8"), ("gemma-2-2b", "0.3")):
        check(f"effective step, {m}", e[(c.model == m).to_numpy()].mean(), v)
    gap = 100 * (c.cap_100 - c.gain_effect_weighted)
    check("settings with capture below the weighted gain", 100 * (gap < 0).mean(), "59", "%")
    check("  largest gap below", -gap.min(), "16"); check("  largest gap above", gap.max(), "23")
    h = pd.read_csv(RES / "second_sweep_rerun/heldout.csv")
    for m, v, w in (("gemma-3-1b", "1.5", "1.2"), ("gemma-2-2b", "1.1", "0.9"), ("qwen3-1.7b", "1.4", "1.2")):
        q = h[h.model == m]
        check(f"held-out pairs, {m}", 100 * q.heldout_miss.mean(), v); check("  halves differ by", 100 * q.halves_differ.mean(), w)

    flips, scaled, natural, larger = [], [], [], []
    for _, g in d["steps"].groupby(KEY):
        g = g.sort_values("p"); one = g[np.isclose(g.p, 1)].iloc[0]; w = one.gain_effect_weighted
        flips.append(abs(curve(g.p, g.flip_true)(w) - one.flip_feat)); scaled.append(abs(one.flip_true * one.capture - one.flip_feat))
        if 1 / w <= 2:
            goal = float(curve(g.p, g.direct)(1)); through = curve(g.p, g.direct * g.capture)
            natural.append(abs(through(1) / goal - 1)); larger.append(abs(through(1 / w) / goal - 1))
    check("flips: direct patch at the effective step", 100 * np.mean(flips), "1.5")
    check("flips: direct flips scaled by capture", 100 * np.mean(scaled), "7.1")
    mid = c[(c.cap_100 >= .5) & (c.cap_100 < .7)]
    check("flip ratio where capture is 50-70%", 100 * (mid.flip_feat_100 / mid.flip_true_100).mean(), "41", "%")
    section("Section 7.1: a larger step recovers the effect")
    check("settings with 1 / gain in range", len(larger), "155")
    check("relative error at the natural step", 100 * np.mean(natural), "20", "%"); check("relative error at 1 / gain", 100 * np.mean(larger), "5", "%")
    check("settings improved", 100 * np.mean(np.array(larger) < np.array(natural)), "97", "%")
    m = pd.read_csv(RES / "linear_map.csv"); m["flips"] = m.flip_feat_100 / m.flip_true_100
    with_map = m.linear_map.astype(str).str.lower().isin(["true", "1", "yes", "x"])
    for name, q, a, b in (("without", m[~with_map], "73", "67"), ("with", m[with_map], "101", "99")):
        check(f"{name} linear map: median capture", 100 * q.cap_100.median(), a, "%"); check("  median flip capture", 100 * q.flips.median(), b, "%")


def sec_small_steps(d):
    section("Section 6.2: small steps")
    t = d["first"][~d["first"].task.isin(NATURAL)]
    check("first step sweep, templated: capture at a quarter step", 100 * t.cap_25.mean(), "53", "%")
    check("  at twice the natural step", 100 * t.cap_200.mean(), "92", "%")
    g = d["steps"][d["steps"].task == "entity_track"].groupby("p").gain_effect_weighted.median()
    miss = []
    full = d["second"].set_index(KEY).effect_full
    for k, x in d["steps"].groupby(KEY):
        x = x.sort_values("p"); direct = curve(x.p, x.direct)
        for r in x.itertuples():
            if 0 <= r.gain_effect_weighted * r.p <= 2:
                miss.append((r.p, 100 * abs(direct(r.gain_effect_weighted * r.p) - r.direct * r.capture) / abs(full[k])))
    miss = pd.DataFrame(miss, columns=["p", "e"])
    check("error of the effect up to the natural step, share of the full effect", miss[miss.p <= 1].e.mean(), "0.5", "%")
    check("  beyond the natural step", miss[miss.p > 1].e.mean(), "3.6", "%"); check("  at twice the natural step", miss[miss.p == 2].e.mean(), "7.7", "%")
    check("object tracking: median weighted gain at p = 1", g[1.0], "0.88"); check("  at p = 0.05", g[.05], "0.55")


def sec_extended(d):
    section("Table 2: the extended sweep (three smaller models / 9B / 14 SAEs / natural sentences)")
    s = d["settings"]
    rows = {"fvu_task": ("9.6", "13.8", "15.9", "11.2"), "fvu_generic": ("10.4", "13.7", "14.0", "11.5"),
            "fvu_diff": ("8.8", "10.3", "12.7", "12.2"), "fvu_U": ("7.0", "10.7", "16.2", "11.0")}
    for c, paper in rows.items():
        for g, v in zip(ORDER, paper):
            check(f"line on {c}, {g}", left_out(s[s.group == g], [c], "obs"), v)
    for g, v in zip(ORDER, ("11.5", "13.6", "14.6", "11.9")):
        check(f"guessing the average, {g}", left_out(s[s.group == g], [], "obs"), v)
    for c, paper in {"gain": ("5.4", "11.1", "11.6", "7.9"), "rule_plain": ("3.8", "4.1", "2.2", "4.4"),
                     "gain_effect_weighted": ("3.7", "10.2", "12.6", "4.5"), "gain_start": ("4.7", "39.3", "15.7", "6.6")}.items():
        for g, v in zip(ORDER, paper):
            q = s[s.group == g]; check(f"{c}, {g}", 100 * (q[c] - q.obs).abs().mean(), v)
    e = from_cells(d["ext"], "gain_effect_weighted")
    for g, v in zip(ORDER, ("0.6", "2.6", "1.2", "1.2")):
        check(f"effective step, {g}", e[(d["ext"].group == g).to_numpy()].mean(), v)
    for g, pca, prob in zip(ORDER, ("0.7", "1.5", "1.2", "1.1"), ("1.7", "3.8", "2.6", "4.8")):
        q = s[s.group == g]; w = q[q.pca_share >= .1]
        check(f"untrained subspace, effective step, {g}", 100 * (w.pca_rule - w.pca_cap).abs().mean(), pca)
        check(f"answer probability, effective step, {g}", 100 * (q.rule_prob - q.cap_prob).abs().mean(), prob)
    h = pd.read_csv(RES / "extended_sweep/heldout.csv"); h = h.groupby(h.set.replace(GROUPS))[["rule_miss", "halves_differ"]].mean() * 100
    for g, v, w in zip(ORDER, ("1.3", "3.7", "1.8", "2.9"), ("1.1", "2.1", "1.5", "2.5")):
        check(f"held-out pairs, {g}", h.rule_miss[g], v); check("  halves differ by", h.halves_differ[g], w)


# ---------------------------------------------------------------- appendix

def app_subspaces(d):
    section("Appendix C: does the quality of the subspace matter? (das_val = share of kept-aside pairs answered as A)")
    s = d["settings"]; miss = 100 * (s.rule - s.obs).abs()
    for g, low, high in zip(ORDER, ("0.5", "1.0", "0.6", "0.8"), ("0.6", "3.2", "1.6", "1.2")):
        m = s.group == g
        check(f"error where das_val < 0.5, {g}", miss[m & (s.das_val < .5)].mean(), low)
        check(f"error where das_val >= 0.5, {g}", miss[m & (s.das_val >= .5)].mean(), high)
    check("smallest direct effect in the extended sweep (logits)", d["ext"].effect_U_100.min(), "3.3")


def app_direction():
    section("Appendix G: direction and length of the change inside U (length_U is the squared ratio of lengths)")
    g = pd.read_csv(RES / "gain_first_sweep.csv"); g = g[~((g.task == "entity_track") & (g.model == "gemma-3-1b"))]
    check("settings", len(g), "40"); check("median cosine", g.cos_U.median(), "0.96")
    check("median ratio of lengths", np.sqrt(g.length_U).median(), "0.79")
    check("largest gap between cosine x length and the plain gain", (g.cos_U * np.sqrt(g.length_U) - g.gamma_U).abs().max(), "0.000")


def app_comparisons(d):
    section("Appendix L: lines with more help, and paired differences")
    s = d["settings"]; suite = s[s.set == "suite"]; relu = suite.sae.str.contains("_standard_")
    for name, t, paper in (("12 SAEs", suite[~relu], ("3.0", "2.8", "1.6", "4.3", "1.1")), ("14 SAEs", suite, ("6.3", "6.2", "2.0", "8.2", "1.2"))):
        for c, v in zip(("fvu_generic", "fvu_task", "fvu_U", None), paper):
            miss = []
            for _, q in t.groupby("task"):
                for i in q.index:
                    rest = q.drop(i); k = np.polyfit(rest[c], rest.obs, 1) if c else (0, rest.obs.mean())
                    miss.append(abs(k[1] + k[0] * (q.loc[i, c] if c else 0) - q.loc[i, "obs"]))
            check(f"{name}, other SAEs of the same task, {c or 'their mean'}", 100 * np.mean(miss), v)
        check(f"{name}, effective step", 100 * (t.rule - t.obs).abs().mean(), paper[-1])
    move = pd.read_csv(RES / "extended_sweep/transfer_9b.csv").mae
    check("lines from the small models on 9B, best", move.min(), "12.3"); check("  worst", move.max(), "14.1")
    for g, gain, plain in zip(ORDER, ("-3.1", "-7.6", "-11.4", "-3.4"), ("-3.2", "-1.5", "-1.1", "-3.3")):
        q = s[s.group == g]; e = lambda c: 100 * (q[c] - q.obs).abs()
        check(f"effective step minus weighted gain, {g}", (e("rule") - e("gain_effect_weighted")).mean(), gain)
        check(f"effective step minus g(plain gain), {g}", (e("rule") - e("rule_plain")).mean(), plain)


def app_cost(d):
    section("Appendix D, table of step sizes: error when the response is measured at fewer steps")
    sets = {"13": (STEPS, ("0.6", "2.6", "1.2", "1.2")), "6": ([.25, .5, .6, .75, 1, 1.25], ("0.6", "2.6", "1.2", "1.2")),
            "3": ([.5, .75, 1], ("0.8", "2.9", "1.7", "1.6")), "4": ([.25, .5, 1, 2], ("1.7", "4.4", "3.3", "1.7"))}
    for n, (steps, paper) in sets.items():
        for g, v in zip(ORDER, paper):
            c = d["second"] if g == "three" else d["ext"][d["ext"].group == g]
            check(f"{n} steps, {g}", np.nanmean(from_cells(c, "gain_effect_weighted", steps)), v)


def app_per_pair():
    section("Appendices C and D: per-pair files (three subspace fits, number of gradients)")
    spread, full, one, cheap, total = [], [], [], [], []
    for f in sorted(glob.glob(str(RES / "second_sweep_rerun/per_pair/*/*.csv.gz"))):
        t = pd.read_csv(f); t = t[t.route == "U"]
        for _, x in t.groupby("dictionary"):
            n = x[np.isclose(x.p, 1)]; by_fit = n.groupby("seed")[["sae", "direct"]].sum()
            spread.append((100 * by_fit.sae / by_fit.direct).std(ddof=1))
            cap = n.sae.sum() / n.direct.sum(); g = x.groupby("p").direct.mean()
            num, den = (sum(n[k + t_].sum() for t_ in PATH) for k in "nd")
            total.append(den / len(PATH) / n.direct.sum())
            mid = n["n0.5"].sum() / n["d0.5"].sum(); G = curve(g.index, g.values)
            few = [g.index[np.argmin(abs(g.index - p))] for p in (.25, .5, .6, .75, 1, 1.25)]; H = curve(few, g[few].values)
            full.append(abs(G(num / den) / G(1) - cap)); one.append(abs(G(mid) / G(1) - cap)); cheap.append(abs(H(mid) / H(1) - cap))
    check("standard deviation of capture over three subspace fits", np.mean(spread), "0.9")
    check("effective step with five gradients", 100 * np.mean(full), "0.6")
    check("effective step with one gradient, halfway", 100 * np.mean(one), "0.7")
    check("one gradient and six direct steps", 100 * np.mean(cheap), "0.7")
    check("<G, u> divided by the direct effect, median", np.median(total), "1.00")


def app_latents(d):
    section("Appendix K: share of the passed-on change carried by latents that were silent before the patch")
    m = d["steps"].groupby("p").new_latent_share.median()
    for p, v in ((.05, "4"), (.5, "26"), (1., "47"), (2., "79")):
        check(f"p = {p}", 100 * m[p], v, "%")
    n = d["steps"][np.isclose(d["steps"].p, 1)]
    check("correlation with capture at p = 1", n.new_latent_share.corr(n.capture), "-0.09")


def app_extended(d, latex):
    section("Appendix L: size of single errors, errors by task, FVU")
    s = d["settings"].copy(); s["miss"] = 100 * (s.rule - s.obs).abs(); s["gain_miss"] = 100 * (s.gain_effect_weighted - s.obs).abs()
    for g, two, five in zip(ORDER, ("96", "73", "83", "78"), ("100", "93", "96", "100")):
        q = s[s.group == g]
        check(f"within 2 points, {g}", 100 * (q.miss <= 2).mean(), two, "%"); check(f"within 5 points, {g}", 100 * (q.miss <= 5).mean(), five, "%")
    for g, task, v in zip(ORDER, ("35", "44", "50", "36"), ("18", "23", "22", "18")):
        q = s[s.group == g]
        check(f"median FVU on task tokens, {g}", 100 * q.fvu_task.median(), task, "%")
        check(f"median FVU on generic text, {g}", 100 * q.fvu_generic.median(), v, "%")
    suite = s[s.set == "suite"].copy(); suite["arch"] = suite.sae.str.extract(r"sb_(.*?)_16k")[0]
    by_arch = suite.groupby("arch").miss.mean()
    check("seven architectures: smallest mean error (Gated)", by_arch.min(), "0.8"); check("  largest (ReLU + L1)", by_arch.max(), "1.9")
    span = 100 * suite.groupby("sae").obs.agg(np.ptp)
    check("one SAE, best minus worst task: smallest", span.min(), "24"); check("  largest", span.max(), "42")
    rho = [spearmanr(q.fvu_generic, q.obs)[0] for _, q in suite[suite.arch != "standard"].groupby("task")]
    check("FVU against capture within one task, weakest rho", max(rho), "-0.68"); check("  strongest rho", min(rho), "-0.81")
    pairs = pd.read_csv(RES / "extended_sweep/per_pair.csv"); pairs["group"] = pairs.set.replace(GROUPS); m = pairs.groupby("group").mean(numeric_only=True)
    for g, rule, ratio in zip(ORDER, ("1.9", "5.7", "3.4", "2.8"), ("7.9", "16.6", "12.9", "9.2")):
        check(f"single pairs, effective step, {g}", m.mae_rule[g], rule, "%"); check(f"single pairs, one ratio, {g}", m.mae_one_ratio[g], ratio, "%")
    t = s.groupby(["group", "task"])[["obs", "gain_effect_weighted", "gain_miss", "miss"]].mean()
    t[["obs", "gain_effect_weighted"]] *= 100
    print("\n  Errors by task: capture %, weighted gain %, error of the gain, error of the effective step")
    print(t.round(1).to_string())
    if latex:
        for task in ("people_cities", "people_foods", "entity_track", "switch_state", "ioi_control"):
            print(task.replace("_", " "), *(f"& {r.obs:.0f} & {r.gain_effect_weighted:.0f} & {r.gain_miss:.1f} & {r.miss:.1f}"
                                            for r in (t.loc[(g, task)] for g in ORDER[:3])), r"\\")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="skip the per-pair files"); ap.add_argument("--table", action="store_true")
    a = ap.parse_args(); d = load()
    sec_what_gets_lost(d); sec_predicting(d); sec_small_steps(d); sec_extended(d)
    app_subspaces(d); app_direction(); app_cost(d); app_comparisons(d)
    if not a.fast:
        app_per_pair()
    app_latents(d); app_extended(d, a.table)
    print(f"\n{'all numbers agree' if not bad else str(len(bad)) + ' differ: ' + '; '.join(bad)}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
