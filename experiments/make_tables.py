"""Summarise the experiment results.

python experiments/make_tables.py
For base_models: average value and average rank per noise level, Friedman test, Wilcoxon signed-rank (R+, R-, p) and
pairwise win-tie-loss, in the format of Tanveer et al. (2026). For the other experiments: mean over datasets of the
per-dataset mean over splits. Everything is printed as Markdown and saved to results/tables.md.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon, f as fdist
from common import RESULTS

out = []


def emit(s=""):
    print(s)
    out.append(s)


def md(df, fmt="{:.2f}", index=True):
    if not index:
        df = df.reset_index().set_index(df.index.names[0]) if df.index.nlevels > 1 else df
    cols = [str(c) for c in df.columns]
    emit("| " + " | ".join([df.index.name or ""] + cols) + " |")
    emit("|" + "---|" * (len(cols) + 1))
    for i, r in df.iterrows():
        emit("| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]) + " |")
    emit()


def base_models():
    f = RESULTS / "base_models.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    g = d.groupby(["dataset", "noise", "method"]).mean(numeric_only=True).reset_index()
    M = g.dataset.nunique()
    measures = [("accuracy", "Accuracy (%) of the point prediction", True, ["LSTSVM", "GBLSTSVM", "CP-LSTSVM (point)"]),
                ("silent_error_rate", "Silent error rate (%)", False, ["LSTSVM", "GBLSTSVM", "CP-LSTSVM 95%", "CP-LSTSVM 90%"]),
                ("worst_class_accuracy", "Worst-class rate (%)", True, ["LSTSVM", "GBLSTSVM", "CP-LSTSVM 95%", "CP-LSTSVM 90%"])]
    for col, title, hi, meths in measures:
        emit(f"## {title}: average and average rank ({M} two-class datasets)\n")
        avg, rk, fr = {}, {}, []
        for nz, x in g.groupby("noise"):
            P = x.pivot(index="dataset", columns="method", values=col)[meths].dropna().round(2)
            ranks = np.array([rankdata(-r if hi else r) for r in P.values]).mean(0)
            avg[f"{int(100 * nz)}%"], rk[f"{int(100 * nz)}%"] = P.mean().values, ranks
            l, m = len(meths), len(P)
            chi2 = 12 * m / (l * (l + 1)) * ((ranks ** 2).sum() - l * (l + 1) ** 2 / 4)
            FF = (m - 1) * chi2 / (m * (l - 1) - chi2)
            crit = fdist.ppf(0.95, l - 1, (l - 1) * (m - 1))
            fr.append((f"{int(100 * nz)}%", chi2, FF, crit, "rejected" if FF > crit else "not rejected"))
            prop = meths[2]
            for b in ("LSTSVM", "GBLSTSVM"):
                diff = (P[prop] - P[b]) if hi else (P[b] - P[prop])
                nzd = diff[diff != 0]; rr = rankdata(np.abs(nzd))
                w, t, lo = (diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()
                emit(f"- noise {int(100 * nz)}%: {prop} vs {b}: R+ {rr[nzd > 0].sum():.1f}, R- {rr[nzd < 0].sum():.1f}, "
                     f"p = {wilcoxon(nzd).pvalue:.3g}, win/tie/loss {w}/{t}/{lo}")
        emit()
        md(pd.DataFrame(avg, index=meths).T.rename_axis("Average"))
        md(pd.DataFrame(rk, index=meths).T.rename_axis("Average rank"))
        md(pd.DataFrame(fr, columns=["noise", "chi2_F", "F_F", "F crit (5%)", "null hypothesis"]).set_index("noise"))


def simple(name, by, value_cols):
    f = RESULTS / f"{name}.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    g = d.groupby(["dataset"] + by).mean(numeric_only=True).reset_index()
    emit(f"## {name} ({g.dataset.nunique()} datasets)\n")
    md(g.groupby(by)[value_cols].mean(), index=False)


if __name__ == "__main__":
    for k in ("linear", "rbf"):
        simple(f"conformal_{k}", ["alpha", "method"], ["coverage", "worst_class_coverage", "single_label_rate", "avg_set_size"])
    simple("label_noise", ["noise", "method"], ["coverage", "single_label_rate", "silent_error_rate"])
    base_models()
    (RESULTS / "tables.md").write_text("\n".join(out))
