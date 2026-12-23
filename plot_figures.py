"""Draw Figs. 1-4 of the paper from data/ into figures/.  No simulation runs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / 'data', ROOT / 'figures'

COUNTING, GREEDY, ADAPTIVE, STATIONARY = '#c8372a', '#1c7f60', '#2b6ca8', '#a070c8'
INK, GUIDE, LOSS = '#000000', '#999999', '#767b84'
DASH = (0, (4, 2))

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 8.5, 'axes.labelsize': 8.5, 'axes.titlesize': 7.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
    'axes.linewidth': .65, 'lines.linewidth': 1., 'pdf.fonttype': 42,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6,
    'xtick.minor.size': 1.4, 'ytick.minor.size': 1.4,
    'xtick.major.width': .65, 'ytick.major.width': .65,
    'xtick.minor.width': .5, 'ytick.minor.width': .5,
    'xtick.major.pad': 2., 'ytick.major.pad': 2., 'axes.labelpad': 1.8,
    'legend.frameon': False, 'legend.handlelength': 1.6,
    'legend.handletextpad': .35, 'legend.columnspacing': .8,
    'legend.borderaxespad': .1, 'hatch.linewidth': .4,
})

WIDTH, HEIGHT, ASPECT = 247.68, 134.28, 0.9543631442419844    # canvas in points


def axes_pair(lefts=(29.16, 150.587), width=90.407):
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    return fig, [fig.add_axes([x / WIDTH, 24 / HEIGHT, width / WIDTH,
                               width * ASPECT / HEIGHT]) for x in lefts]


def tag(ax, text):
    ax.text(.04, .95, text, transform=ax.transAxes, va='top', fontsize=8)


def legend(fig, handles, **kw):
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, 1.0),
               ncol=len(handles), **kw)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=300)
    plt.close(fig)


def fig1():
    z = np.load(DATA / 'fig1_sweep.npz')
    x = z['deltas']
    fig, (a, b) = axes_pair()
    a.plot(x, z['F_glob'], color=INK, ls=DASH, lw=1.05, zorder=5)
    for name, color, marker in (('counting', COUNTING, 'o'), ('adaptive', ADAPTIVE, 's')):
        a.errorbar(x, z[f'{name}_F_cl'] + z[f'{name}_E_F'],
                   yerr=z[f'{name}_se_recovered'], color=color, marker=marker,
                   ms=2.3, lw=.8, elinewidth=.7, mew=0, zorder=4)
    a.set(xlabel=r'$\Delta/\gamma$', ylabel=r'$F_{\rm cl}+\mathbb{E}[F(\chi)]$',
          xlim=(-.035, 1.035), ylim=(1, 13.7), xticks=[0, .5, 1], yticks=[4, 8, 12])
    a.set_title('(a) Accessible information', pad=3)
    styles = (('counting', COUNTING, 'o', '-'), ('greedy', GREEDY, '^', DASH),
              ('adaptive', ADAPTIVE, 's', '-'))
    for name, color, marker, ls in styles:
        b.plot(x, z[f'{name}_leak'], color=color, marker=marker, ms=2.1, lw=.8,
               ls=ls, mew=0)
    b.set(xlabel=r'$\Delta/\gamma$', ylabel=r'$4\,\mathrm{Var}_{r_N}(\beta^S_{r_N})$',
          xlim=(-.035, 1.035), ylim=(-0.22, 3.8), xticks=[0, .5, 1], yticks=[0, 1.5, 3])
    b.set_title('(b) Readout loss', pad=3)
    legend(fig, [Line2D([], [], color=INK, ls=DASH, lw=1, label=r'$F^{\rm glob}_N$')]
           + [Line2D([], [], color=c, ls=ls, marker=m, ms=2.3, lw=.8, label=n)
              for n, c, m, ls in styles], handlelength=1.3)
    save(fig, 'fig1')


def fig2():
    z = np.load(DATA / 'fig2_connection.npz')
    fig, (a, b) = axes_pair()
    a.plot(z['t'], z['counting_paths'], color=COUNTING, lw=.4, alpha=.35)
    a.plot(z['t'], z['adaptive_paths'], color=ADAPTIVE, lw=.8, zorder=6)
    a.axhline(z['adaptive_paths'][0, 0], color=INK, lw=.8, ls=(0, (3, 2.4)), zorder=8)
    a.set(xlabel=r'$\gamma t$', ylabel=r'$\beta^{\rm full}$', xlim=(-.05, 5.05),
          ylim=(0, 3), xticks=[0, 2.5, 5], yticks=[0, .8, 1.6, 2.4])
    a.text(4.65, 2.48, 'counting', ha='right', color=COUNTING, fontsize=7)
    a.text(.25, 1.12, 'adaptive', color=ADAPTIVE, fontsize=7)
    tag(a, '(a)')
    for T, color, ls in ((5, ADAPTIVE, '-'), (10, INK, DASH)):
        loss = z[f'loss_T{T}']
        b.plot(np.arange(len(loss)) * .01, loss, color=color, lw=1.1, ls=ls)
        b.plot([T], [loss[-1]], marker='o', ms=3.5, color=color, mec='white',
               mew=.6, zorder=6)
    b.plot([5, 5], [0, z['loss_T10'][500]], color=GUIDE, lw=.7, ls=':')
    b.axhline(0, color=GUIDE, lw=.5, zorder=1)
    b.set(xlabel=r'stopping time $\gamma t$', ylabel=r'$4\,\mathrm{Var}(\beta^S)$',
          xlim=(0, 10), ylim=(-.007, .086), xticks=[0, 5, 10], yticks=[0, .04, .08])
    b.text(1.3, .034, r'$\gamma T=5$', color=ADAPTIVE, fontsize=7)
    b.text(6.0, .077, r'$\gamma T=10$', color=INK, fontsize=7)
    tag(b, '(b)')
    save(fig, 'fig2')


def fig3():
    z = np.load(DATA / 'fig3_stationary.npz')
    t, F = z['t'][1:], z['F_glob'][1:]
    styles = (('counting', COUNTING, '-', 'counting'), ('greedy', GREEDY, '-', 'greedy'),
              ('stationary', STATIONARY, '-', r'stationary $G_\infty$'),
              ('finite', ADAPTIVE, (0, (3.5, 2.5)), r'$G_k$, $\gamma T=30$'))
    fig, axes = axes_pair(lefts=(36.0, 155.5), width=85.0)
    for ax, scale in zip(axes, (1, F)):
        for name, color, ls, _ in styles:
            ax.plot(t, z[f'{name}_loss'][1:] / scale, color=color, ls=ls, lw=1.1)
        ax.set(yscale='log', xlim=(0, t[-1]), xticks=[0, 10, 20, 30],
               xlabel=r'stopping time $\gamma t_n$')
    axes[0].set(ylim=(2e-4, 80), ylabel=r'$4\,\mathrm{Var}_{r_n}(\beta^S_{r_n})$',
                yticks=[1e-3, 1e-2, 1e-1, 1, 10])
    axes[1].set(ylim=(5e-5, 1.5), ylabel=r'loss$\,/\,F^{\rm glob}_n$',
                yticks=[1e-4, 1e-3, 1e-2, 1e-1, 1])
    tag(axes[0], '(a)')
    tag(axes[1], '(b)')
    legend(fig, [Line2D([], [], color=c, ls=ls, lw=1.1, label=label)
                 for _, c, ls, label in styles])
    save(fig, 'fig3')


def fig4():
    z = np.load(DATA / 'fig4_budget.npz')
    t, ceiling = z['t'], z['ceiling']
    red, blue, gray = '#e4a29c', '#a9c4de', '#c9cbcf'
    fig, axes = axes_pair()
    for ax, name, letter in zip(axes, ('counting', 'adaptive'), 'ab'):
        F_cl, E_F, loss = (z[f'{name}_{k}'] for k in ('F_cl', 'E_F', 'leak'))
        ax.fill_between(t, 0, F_cl, facecolor=red, edgecolor='none')
        ax.fill_between(t, F_cl, F_cl + E_F, facecolor=blue, edgecolor=ADAPTIVE,
                        hatch='////', lw=0)
        ax.fill_between(t, F_cl + E_F, F_cl + E_F + loss, facecolor=gray,
                        edgecolor=LOSS, hatch='...', lw=0)
        for y in (F_cl, F_cl + E_F):
            ax.plot(t, y, color='#333333', lw=.35)
        ax.plot(t, ceiling, color=INK, lw=1.05, ls=DASH, zorder=5)
        ax.set(xlabel=r'$\gamma t_k$', xlim=(0, 10), ylim=(0, ceiling[-1] * 1.06),
               xticks=[0, 5, 10], yticks=[0, 5, 10])
        tag(ax, f'({letter}) {name}')
    axes[0].set_ylabel(r'$F$')
    legend(fig, [Patch(facecolor=red, label=r'$F_{\rm cl}$'),
                 Patch(facecolor=blue, edgecolor=ADAPTIVE, hatch='////', lw=0,
                       label=r'$\mathbb{E}[F(\chi_{r_k})]$'),
                 Patch(facecolor=gray, edgecolor=LOSS, hatch='...', lw=0,
                       label=r'$4\,\mathrm{Var}(\beta^S_{r_k})$'),
                 Line2D([], [], color=INK, ls=DASH, lw=1, label=r'$F^{\rm glob}_k$')],
           handlelength=1.3)
    save(fig, 'fig4')


if __name__ == '__main__':
    for draw in (fig1, fig2, fig3, fig4):
        draw()
