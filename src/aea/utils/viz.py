"""Render a reproducible budget curve without an interactive backend."""

from collections import defaultdict

import numpy as np


def budget_plot(rows,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = defaultdict(list)
    for item in rows:
        groups[(item["method"],float(item["budget"]))].append(item)
    fig,axes = plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
    for method in sorted({key[0] for key in groups}):
        budgets = sorted(key[1] for key in groups if key[0]==method)
        for ax,metric,label in zip(axes,("unknown_acc","false_new_class_rate"),("Novel cluster accuracy","Nuisance false-new rate")):
            points = [[row[metric] for row in groups[method,b] if row.get(metric) is not None] for b in budgets]
            items = [(b,np.mean(p),np.std(p)) for b,p in zip(budgets,points) if p]
            if not items:
                continue
            x,y,err = map(np.asarray,zip(*items))
            ax.plot(x,y,marker="o",label=method)
            ax.fill_between(x,np.maximum(y-err,0),np.minimum(y+err,1),alpha=.13)
            ax.set(xlabel="Available expert budget",ylabel=label,ylim=(-.03,1.03))
    for ax in axes:
        if ax.lines:
            ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(path,dpi=150)
    plt.close(fig)
