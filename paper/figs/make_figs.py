"""All paper figures. Run from qec_maxsat_gap/:  python3 paper/figs/make_figs.py     (data: paper/figs/fig_data.py -> paper/figs/data/, logs/lib_study/sat_*.txt)
Style: IEEE column widths, one sans-serif family incl. math, 7-8 pt.  Colour = meaning, same in every figure:
 blue = library gap (ours; light blue = secondary settings), orange = Relay-BP iteration count, greys = solution weights / references."""
import json, collections, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
BLUE, MID, LIGHT, PALE, ORANGE, G1, G2, G3, TXT = '#0072B2', '#4F9CC8', '#93C1DC', '#E4F0F7', '#C97800', '#5F5F5F', '#A6A6A6', '#E3E3E3', '#222222'
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Arial'], 'mathtext.fontset': 'stixsans', 'font.size': 7.5, 'axes.labelsize': 7.5, 'axes.titlesize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'text.color': TXT, 'axes.labelcolor': TXT, 'xtick.color': TXT, 'ytick.color': TXT, 'axes.edgecolor': '#808080', 'axes.linewidth': .6,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'grid.color': '#ECECEC', 'grid.linewidth': .5, 'pdf.fonttype': 42, 'legend.frameon': False})
def save(fig, n): fig.savefig(f'paper/figs/{n}.pdf'); fig.savefig(f'paper/figs/{n}.png', dpi=250); plt.close(fig)
load = lambda c: json.load(open(f'paper/figs/data/{c}.json'))

def overview():
    W, H = 7.16, 2.38
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    TEAL, PALE_TEAL, PALE_ORG = '#007E5D', '#E6F4EF', '#FDF3E3'
    F = '#F5F5F5'

    # Layout coordinates (5 panels)
    X = [.05, 1.37, 2.69, 4.21, 5.83]
    ws = [1.14, 1.14, 1.18, 1.44, 1.28]
    y0, ph = .10, 1.66   # panel bottom and height (top = 1.76)

    def panel(x, w, n, title, sub, face, ec='none'):
        ax.add_patch(FancyBboxPatch((x, y0), w, ph, boxstyle='round,pad=0,rounding_size=.05', fc=face, ec=ec, lw=.7))
        ax.text(x + .14, y0 + ph - .15, f'{n}', fontsize=7, color='white', ha='center', va='center', weight='bold',
                bbox=dict(boxstyle='circle,pad=.17', fc=G1 if n < 4 else BLUE, ec='none'))
        ax.text(x + .26, y0 + ph - .15, title, fontsize=7.6, va='center', weight='bold', color=TXT)
        ax.text(x + w / 2, y0 + .15, sub, fontsize=6.4, ha='center', va='center', color=G1, linespacing=1.15)

    def arrow(x0, x1, y, c=G1, lw=.9):
        ax.annotate('', (x1, y), (x0, y), arrowprops=dict(arrowstyle='-|>', lw=lw, color=c, shrinkA=0, shrinkB=0, mutation_scale=7))

    # Top zone banners
    ax.text(X[0], 2.24, 'Offline, once', fontsize=8, weight='bold', color=G1, va='center')
    ax.plot([X[0], X[2] + ws[2]], [2.14, 2.14], color=G2, lw=.85)
    ax.text(X[3], 2.24, 'Online, every shot (0.2–2.8 $\\mu$s)', fontsize=8, weight='bold', color=BLUE, va='center')
    ax.plot([X[3], X[4] + ws[4]], [2.14, 2.14], color=BLUE, lw=.85)

    # Panels
    specs = [
        (1, 'Collect failures', 'simulate at 2× noise,\nkeep failure residuals', F),
        (2, 'Shorten', 'extract shortest route\nsupported on residual', F),
        (3, 'Build library $Z$', 'copy by symmetries,\nindex fault $\\to$ routes', F),
        (4, 'Score output $\\hat{e}$', 'scan only routes\ntouching faults of $\\hat{e}$', PALE),
        (5, 'Gate / act', 'spend extra effort only\non flagged shots', PALE),
    ]
    for x, wd, (n, t, s, fc) in zip(X, ws, specs):
        panel(x, wd, n, t, s, fc)

    # Inter-panel arrows (1->2, 2->3, 3->4 labeled library Z)
    ymid = y0 + ph * .54
    arrow(X[0] + ws[0] + .03, X[1] - .03, ymid, G1)
    arrow(X[1] + ws[1] + .03, X[2] - .03, ymid, G1)
    arrow(X[2] + ws[2] + .03, X[3] - .03, ymid, BLUE, lw=1.05)
    ax.text((X[2] + ws[2] + X[3]) / 2, ymid + .10, 'library\n$Z$', fontsize=6.4, color=BLUE, ha='center', va='bottom', weight='bold', linespacing=1.22)

    # Matching top input pills: offline circuit DEM -> Panel 1, online decoder output -> Panel 4
    p1x, p1w = X[0] + .03, ws[0] - .06
    ax.add_patch(FancyBboxPatch((p1x, 1.88), p1w, .20, boxstyle='round,pad=0,rounding_size=.04', fc='white', ec=G2, lw=.75))
    ax.text(p1x + p1w / 2, 1.98, 'circuit model $(H, L, p)$', fontsize=6.4, color=G1, ha='center', va='center', weight='bold')
    ax.annotate('', (X[0] + ws[0] / 2, y0 + ph + .01), (X[0] + ws[0] / 2, 1.88),
                arrowprops=dict(arrowstyle='-|>', lw=.85, color=G1, shrinkA=0, shrinkB=0, mutation_scale=7))

    px, pw = X[3] + .06, ws[3] - .12
    ax.add_patch(FancyBboxPatch((px, 1.88), pw, .20, boxstyle='round,pad=0,rounding_size=.04', fc='white', ec=BLUE, lw=.8))
    ax.text(px + pw / 2, 1.98, 'decoder output $\\hat{e}$ only', fontsize=6.7, color=BLUE, ha='center', va='center', weight='bold')
    ax.annotate('', (X[3] + ws[3] / 2, y0 + ph + .01), (X[3] + ws[3] / 2, 1.88),
                arrowprops=dict(arrowstyle='-|>', lw=.95, color=BLUE, shrinkA=0, shrinkB=0, mutation_scale=7))

    # --- Panels 1-3: Lattice schematics ---
    def grid(x, wd):   # 7 x 5 lattice centered horizontally
        dx = .135; dy = .135
        x0 = x + (wd - 6 * dx) / 2; yg = .64
        g = lambda i, j: (x0 + dx * i, yg + dy * j)
        p = np.array([g(i, j) for i in range(7) for j in range(5)])
        ax.scatter(p[:, 0], p[:, 1], s=2.0, color='#C6C6C6', lw=0, zorder=2)
        return g

    def path(g, q, c, lw=1.3, z=3):
        p = np.array([g(*v) for v in q])
        ax.plot(p[:, 0], p[:, 1], color=c, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=z)

    short = [(0, 2), (1, 2), (2, 3), (3, 3), (4, 2), (5, 2), (6, 2)]
    loops = [
        [(0, 0), (1, 0), (2, 1), (1, 1), (0, 0)],
        [(3, 0), (4, 0), (5, 1), (4, 1), (3, 0)],
        [(4, 4), (5, 4), (6, 3), (5, 3), (4, 4)],
        [(0, 4), (1, 4), (1, 3), (0, 3), (0, 4)],
    ]

    # Panel 1: residual r = e ⊕ ê
    g = grid(X[0], ws[0])
    path(g, short, G1, 1.35); [path(g, l, G1, 1.15) for l in loops]
    ax.text(X[0] + ws[0] / 2, 1.40, 'residual $r = e \\oplus \\hat{e}$', fontsize=6.6, ha='center', va='center', color=TXT)
    ax.text(X[0] + ws[0] / 2, .51, 'route + harmless loops', fontsize=6.2, ha='center', va='center', color=G1, style='italic')

    # Panel 2: shorten to logical route z
    g = grid(X[1], ws[1])
    [path(g, l, '#DCDCDC', .95, 2) for l in loops]
    path(g, short, BLUE, 1.85, 4)
    ax.text(X[1] + ws[1] / 2, 1.40, 'short route $z$', fontsize=6.6, ha='center', va='center', color=BLUE, weight='bold')
    ax.text(X[1] + ws[1] / 2, .51, '$Hz=0,\\; Lz\\neq 0$', fontsize=6.3, ha='center', va='center', color=BLUE)

    # Panel 3: shifted copies + memory badge
    g = grid(X[2], ws[2])
    for dy, c in ((-2, LIGHT), (-1, MID), (0, BLUE), (1, LIGHT)):
        path(g, [(a, b + dy) for a, b in short], c, 1.5)
    ax.text(X[2] + ws[2] / 2, 1.40, 'time / space shifts', fontsize=6.5, ha='center', va='center', color=TXT)
    ax.add_patch(FancyBboxPatch((X[2] + .16, .43), ws[2] - .32, .16, boxstyle='round,pad=0,rounding_size=.03', fc='white', ec=G2, lw=.6))
    ax.text(X[2] + ws[2] / 2, .51, '0.1–1.7 MB index', fontsize=6.1, ha='center', va='center', color=G1)

    # --- Panel 4: Formula + concrete route overlap comparison ---
    # Equation box
    ax.add_patch(FancyBboxPatch((X[3] + .07, 1.29), ws[3] - .14, .21, boxstyle='round,pad=0,rounding_size=.03', fc='white', ec=MID, lw=.65))
    ax.text(X[3] + ws[3] / 2, 1.395, '$\\mathrm{LG}_Z(\\hat{e})=\\min_{z}[w(z)-2w(z\\cap\\hat{e})]$',
            fontsize=6.2, ha='center', va='center', color=TXT)

    # Mini legend
    lx = X[3] + .12
    ax.scatter([lx], [1.18], s=15, color=BLUE, lw=0, zorder=4)
    ax.text(lx + .07, 1.18, 'in $\\hat{e}$', fontsize=6.3, color=BLUE, va='center')
    ax.scatter([lx + .46], [1.18], s=15, fc='white', ec=G1, lw=.8, zorder=4)
    ax.text(lx + .53, 1.18, 'in alt. $\\hat{e}\\oplus z$', fontsize=6.3, color=G1, va='center')

    def route_row(y, on, badge, bcol, bgcol):
        x0 = X[3] + .12
        pts = x0 + np.arange(6) * .105
        ax.plot(pts, [y] * 6, color=G2, lw=.9, zorder=3)
        k = np.arange(6) < on
        ax.scatter(pts[~k], [y] * (~k).sum(), s=16, fc='white', ec=G1, lw=.8, zorder=4)
        ax.scatter(pts[k], [y] * k.sum(), s=16, color=BLUE, lw=0, zorder=4)
        bx = pts[-1] + .08
        bw = X[3] + ws[3] - .07 - bx
        ax.add_patch(FancyBboxPatch((bx, y - .11), bw, .22, boxstyle='round,pad=0,rounding_size=.03', fc=bgcol, ec=bcol, lw=.65))
        ax.text(bx + bw / 2, y, badge, fontsize=6.0, ha='center', va='center', color=bcol, weight='bold', linespacing=1.05)

    # Safe row on TOP, Risky row on BOTTOM
    y_safe, y_risk = .96, .62
    route_row(y_safe, 1, 'LG $\\gg$ 0\nsafe', TEAL, PALE_TEAL)
    route_row(y_risk, 3, 'LG $\\approx$ 0\nrisky', ORANGE, PALE_ORG)

    # --- Panel 5: Fast accept path vs Flagged slow path ---
    def step_arrow(x0, y0a, x1, y1a, c):
        xm = (x0 + x1) / 2
        ax.plot([x0, xm, xm], [y0a, y0a, y1a], color=c, lw=.95, solid_capstyle='round', solid_joinstyle='round', zorder=5)
        ax.annotate('', (x1, y1a), (xm, y1a), arrowprops=dict(arrowstyle='-|>', lw=.95, color=c, shrinkA=0, shrinkB=0, mutation_scale=7), zorder=5)

    # Fast path (Accept) box: y in [1.14, 1.48] (center 1.31)
    ax.add_patch(FancyBboxPatch((X[4] + .08, 1.14), ws[4] - .16, .34, boxstyle='round,pad=0,rounding_size=.04', fc=PALE_TEAL, ec=TEAL, lw=.85))
    ax.text(X[4] + ws[4] / 2, 1.365, 'Accept directly', fontsize=6.9, ha='center', va='center', color=TEAL, weight='bold')
    ax.text(X[4] + ws[4] / 2, 1.225, 'most shots (no extra cost)', fontsize=5.8, ha='center', va='center', color=G1)

    # Flagged slow-path container: y in [0.40, 1.05] (center 0.725)
    ax.add_patch(FancyBboxPatch((X[4] + .08, .40), ws[4] - .16, .65, boxstyle='round,pad=0,rounding_size=.04', fc=PALE_ORG, ec=ORANGE, lw=.8, ls='--'))
    ax.text(X[4] + ws[4] / 2, .985, 'Flagged (few %)', fontsize=6.1, ha='center', va='center', color=ORANGE, weight='bold')
    for yy, txt in ((.84, 'Discard (post-select)'), (.655, 'Gated AR (9–20× less)'), (.47, 'Re-decode (longer run)')):
        ax.add_patch(FancyBboxPatch((X[4] + .13, yy - .072), ws[4] - .26, .144, boxstyle='round,pad=0,rounding_size=.025', fc='white', ec=ORANGE, lw=.6))
        ax.text(X[4] + ws[4] / 2, yy, txt, fontsize=5.9, ha='center', va='center', color=TXT)

    # Connect Panel 4 Safe/Risky badges cleanly to Panel 5 Accept / Flagged boxes
    step_arrow(X[3] + ws[3] - .07, y_safe, X[4] + .07, 1.31, TEAL)
    step_arrow(X[3] + ws[3] - .07, y_risk, X[4] + .07, .725, ORANGE)

    save(fig, 'fig_overview')

def relay():   # Relay-BP, budget = 2 x failures: tables confirm, hgp, window, bb144
    S = [('BB72\nSI1000', 342, 46.5, 1.8, 4.1), ('BB72\nuniform', 559, 39.5, 22.9, 10.2), ('BB72\nwindows', 187, 40.1, 1.6, .5), ('HGP\n[[225,9,6]]', 202, 22.8, 7.4, 2.0), ('BB144\nuniform', 137, 9.5, 10.2, 1.5)]
    fig, ax = plt.subplots(figsize=(3.45, 2.1)); fig.subplots_adjust(.115, .245, .995, .9); x = np.arange(5); w = .29
    for k, (n, c) in enumerate((('library gap (ours)', BLUE), ('iteration count', ORANGE), ('solution weight', G2))):
        v = [s[2 + k] for s in S]; ax.bar(x + (k - 1) * w, v, w * .92, color=c, label=n)
        for i, y in enumerate(v): ax.text(i + (k - 1) * w, y + .8, f'{y:.1f}', ha='center', va='bottom', fontsize=6.5, color=BLUE if k == 0 else TXT)
    ax.set_xticks(x); ax.set_xticklabels([s[0] for s in S], linespacing=1.15); ax.tick_params(axis='x', length=0); ax.set_ylim(0, 55); ax.set_yticks([0, 10, 20, 30, 40, 50]); ax.set_ylabel('failures caught (%)'); ax.grid(axis='y')
    ax.axvline(3.5, color=G2, lw=.7, ls=(0, (3, 2)), ymax=.8); ax.text(1.5, -.29, 'short routes', transform=ax.get_xaxis_transform(), ha='center', color=G1, fontsize=7); ax.text(4, -.29, 'long routes', transform=ax.get_xaxis_transform(), ha='center', color=G1, fontsize=7)
    fig.legend(*ax.get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(.55, 1.015), handlelength=1.1, handleheight=.7, columnspacing=1.4, handletextpad=.5); save(fig, 'fig_relay')

def budget():
    fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.75), sharey=True); fig.subplots_adjust(.058, .215, .99, .79, wspace=.2)
    for ax, (c, t) in zip(axs, (('72_x1_relay', 'BB72, Relay-BP'), ('72_x1.5_relay', 'BB72, Relay-BP, 1.5×'), ('72_x1_lsd', 'BB72, BP-LSD'), ('108_x1_lsd', 'BB108, BP-LSD'), ('144_x1_lsd', 'BB144, BP-LSD'))):
        d = load(c); b = d['budget']; ax.fill_between(b, d['gap']['lo'], d['gap']['hi'], color=BLUE, alpha=.13, lw=0)
        ax.plot(b, d['gap']['y'], color=BLUE, lw=1.6, label='library gap (ours)', zorder=4); ax.plot(b, d['restricted']['y'], color=G1, lw=1.1, label='restricted weight', zorder=3); ax.plot(b, d['weight']['y'], color=G2, lw=1.1, ls=(0, (4, 1.8)), label='solution weight', zorder=2)
        ax.set_xscale('log'); ax.set_xlim(.1, 10); ax.set_xticks([.1, 1, 10]); ax.set_xticklabels(['0.1', '1', '10']); ax.minorticks_off(); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(True); ax.set_title(t, pad=4)
    axs[0].set_ylabel('failures caught (%)'); fig.supxlabel('shots discarded (%)', fontsize=7.5, y=.01, x=.525); fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(.525, 1.02), handlelength=2, columnspacing=2); save(fig, 'fig_budget')

def calib():
    d = load('72_x1_relay')['bins'][:7]; lab = ['< 0', '0', '0–5', '5–10', '10–15', '15–20', '20–30']; r = np.array([k / n for k, n in d]) * 100; ref = 100 / (1 + np.exp([0, 2.5, 7.5, 12.5, 17.5, 25])); lo = 1e-3
    fig, ax = plt.subplots(figsize=(3.45, 2.0)); fig.subplots_adjust(.15, .185, .995, .9); x = np.arange(7); ax.bar(x, r - lo, .62, bottom=lo, color=BLUE, label='observed (BB72, Relay-BP)'); ax.set_yscale('log'); ax.set_ylim(lo, 300)
    for i, v in enumerate(r): ax.text(i, v * 1.25, f'{int(v + .5 + 1e-9)}%' if v >= 10 else f'{v:.1f}%' if v >= .1 else f'{v:.2f}%' if v >= .01 else f'{v:.3f}%', ha='center', va='bottom', fontsize=7)
    first = True
    for i, v in enumerate(ref, 1):
        if v > lo: ax.plot([i - .43, i + .43], [v, v], color=TXT, lw=1.1, zorder=4, label='if the gap were a probability' if first else None); first = False
        else: ax.annotate('', (i + .4, lo * 1.02), (i + .4, lo * 3.2), arrowprops=dict(arrowstyle='-|>', color=G1, lw=.9, mutation_scale=6, shrinkA=0, shrinkB=0))
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.tick_params(axis='x', length=0); ax.minorticks_off(); ax.set_yticks([1e-3, 1e-2, .1, 1, 10, 100]); ax.set_yticklabels(['0.001', '0.01', '0.1', '1', '10', '100']); ax.set_xlabel('library gap'); ax.set_ylabel('failure rate (%)'); ax.grid(axis='y')
    h, l = ax.get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc='upper center', ncol=2, bbox_to_anchor=(.56, 1.015), handlelength=1.3, handleheight=.7, columnspacing=1.6); save(fig, 'fig_calib')

def sat():
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 1.8), sharey=True); fig.subplots_adjust(.135, .21, .985, .9, wspace=.12)
    G = (('Relay-BP', (('72_x1_relay', 'BB72', BLUE, '-', 'o', (-2, 4), 'right'), ('72_x1.5_relay', '1.5×', MID, (0, (4, 1.6)), 's', (5, -3), 'left'))), ('BP-LSD', (('144_x1_lsd', 'BB144', MID, '-', '^', (-6, 4), 'right'), ('108_x1_lsd', 'BB108', LIGHT, '-', 's', (4, -10), 'right'), ('72_x1_lsd', 'BB72', BLUE, '-', 'o', (0, -10), 'right'))))
    for ax, (t, cells) in zip(axs, G):
        for c, lab, col, ls, mk, off, ha in cells:
            d = collections.defaultdict(list)
            for l in open(f'logs/lib_study/sat_{c}.txt'):
                if not l.startswith('#'): d[int(l.split()[0])].append(float(l.split()[4]))
            ks = sorted(d); y = [np.median(d[k]) for k in ks]; ax.plot(ks, y, color=col, ls=ls, lw=1.3, marker=mk, ms=2.8, mew=0); ax.annotate(lab, (ks[-1], y[-1]), off, textcoords='offset points', ha=ha, va='center' if ha == 'left' else 'baseline', fontsize=7, color=BLUE if col == BLUE else '#33779E')
        ax.set_xscale('log'); ax.set_xlim(.85, 200); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(['1', '10', '100']); ax.minorticks_off(); ax.set_ylim(0, 106); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(True); ax.set_title(t, pad=4)
    axs[0].set_ylabel('failures caught (%)'); fig.supxlabel('learned base routes', fontsize=7.5, y=.01, x=.55); save(fig, 'fig_sat')
if __name__ == '__main__': overview(); relay(); budget(); calib(); sat()
