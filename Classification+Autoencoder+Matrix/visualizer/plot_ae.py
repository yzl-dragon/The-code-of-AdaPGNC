import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
import pathlib
import matplotlib


sns.set(style="whitegrid", font_scale=1.1, context="talk", palette=sns.color_palette("tab20"), color_codes=False)
matplotlib.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams["text.usetex"] = True
plt.rcParams['mathtext.fontset'] = 'stixsans'

xlabels = {
        "elapsed_time": r"$T$ (CPU time in seconds)",
        "grad": r"\# Gradient evaluations",
    }
ylabels = {
    "obj": "Objective function value",
    "gradnorm": "Gradient norm",
    }

def get_instance_paths(problem_name):
    path = pathlib.Path(f"./{problem_name}")
    return [p for p in path.iterdir() if p.is_dir()]


def trim_data(df: pd.DataFrame, timeout, tol_obj):
    idxs = np.where(df["obj"] <= tol_obj)[0]
    if len(idxs):
        df = df[: idxs[0] + 1]
    idxs = np.where(df["elapsed_time"] >= timeout)[0]
    if len(idxs):
        df = df[: idxs[0]]
    return df


xlabels = {
        "elapsed_time": r"$T$ (CPU time in seconds)",
        "grad": r"\# Gradient evaluations",
        "iter": "Iteration"
    }
ylabels = {
        "obj": "Objective function value",
        "gradnorm": "Gradient norm",
    }

timeout = 1000
tol_obj = 0
title = 'Autoencoder'

# Directory
gd_dir = 'result/ae_mnist/ls32-16-32_ts10000_seed0/gd_L_init0.001_L_dec0.9.csv'
agdr_dir = 'result/ae_mnist/ls32-16-32_ts10000_seed0/agdr_L_init0.001_L_dec0.9.csv'
ac_pgm_dir = 'result/ae_mnist/ls32-16-32_ts10000_seed0/acpgm_L_init1_alpha_init1.csv'
adgd_dir_origin = 'result/ae_mnist/ls32-16-32_ts10000_seed0/adapgnc-1_Step1_rho1.csv'
adgd_dir_ocilate = 'result/ae_mnist/ls32-16-32_ts10000_seed0/adapgnc-2_Step1_rho2.csv'


# Data
gd_data = pd.read_csv(gd_dir)
gd_data = trim_data(gd_data, timeout, tol_obj)

agdr_data = pd.read_csv(agdr_dir)
agdr_data = trim_data(agdr_data, timeout, tol_obj)

ac_pgm_data = pd.read_csv(ac_pgm_dir)
ac_pgm_data = trim_data(ac_pgm_data, timeout, tol_obj)

adgd_origin_data = pd.read_csv(adgd_dir_origin)
adgd_origin_data = trim_data(adgd_origin_data, timeout, tol_obj)

adgd_ocilate_data = pd.read_csv(adgd_dir_ocilate)
adgd_ocilate_data = trim_data(adgd_ocilate_data, timeout, tol_obj)


# labels, markers, colors
datas = [gd_data, agdr_data, ac_pgm_data, adgd_origin_data, adgd_ocilate_data]
labels = ['GD-LS', 'AGDR', 'AC-PGM', 'AdaPGNC-1', 'AdaPGNC-2']
colors = ["#f3683c", "#a90b2f","#FFC000", "#565aa7", "#6ea9cf"]
markers = ['s', 'P', '^', 'o', 'D']
mark_sizes = [160, 95, 190, 175, 180]


# Plot time-fun
# Write the grey line
plt.axhline(0.02, lw=1.5, color='lightgray')
plt.axhline(0.03, lw=1.5, color='lightgray')
plt.axhline(0.04, lw=1.5, color='lightgray')
plt.axhline(0.05, lw=1.5, color='lightgray')
plt.axhline(0.06, lw=1.5, color='lightgray')

for df, marker, label, color, mark_size in zip(datas, markers, labels, colors, mark_sizes):
    y = [min(df['obj'][:i+1]) for i in range(len(df['obj']))]
    markevery = max(1, len(df) // 20)
    plt.plot(df['elapsed_time'], y, label=label, lw=5, color=color, marker = marker, markevery = mark_size, markersize = 14, markerfacecolor = 'white', markeredgewidth = 2.5)
plt.xlabel(r"$T$ (CPU time in seconds)")
plt.ylabel(r"Minimal Function Value $f_T$")
plt.yscale('log')
plt.title(title)
plt.xlim(-10, 500)   
plt.legend(fontsize=24)
plt.gcf().set_size_inches(10, 8)

#  Save as pdf
plt.savefig(
    "D:/CodeThings/AdaPGNC/Classification+Autoencoder+Matrix/plots/ae-time-func.pdf",   
    format="pdf",  
    bbox_inches="tight",  
    pad_inches=0.05,  
    dpi=600,  
)
plt.tight_layout()
plt.show()


# Plot time-grad 
for df, marker, label, color, markersize in zip(datas, markers, labels, colors, mark_sizes):
    y = [min(df['gradnorm'][:i+1]) for i in range(len(df['gradnorm']))]
    markevery = max(1, len(df) // 20)
    plt.plot(df['elapsed_time'], y, label=label, lw=5, color=color, marker = marker, markevery = mark_size, markersize = 14, markerfacecolor = 'white', markeredgewidth = 2.5)
plt.xlabel(r"$T$ (CPU time in seconds)")
plt.ylabel(r"Minimal Gradient Norm $g_T$")
plt.yscale('log')
plt.title(title)
plt.xlim(-10, 500)   
plt.legend(fontsize=24)
plt.gcf().set_size_inches(10, 8)  

#  Save as pdf
plt.savefig(
    "D:/CodeThings/AdaPGNC/Classification+Autoencoder+Matrix/plots/ae-time-grad.pdf",   
    format="pdf",  
    bbox_inches="tight",  
    pad_inches=0.05,  
    dpi=600,  
)
plt.tight_layout()
plt.show()


# Plot step size
datas = [agdr_data, ac_pgm_data, adgd_origin_data, adgd_ocilate_data]
labels = ['AGDR', 'AC-PGM', 'AdaPGNC-1', 'AdaPGNC-2']
colors = ["#a90b2f", "#FFC000", "#565aa7", "#6ea9cf"]
markers = ['P', '^', 'o', 'D']

# AGDR
y = [1/x for x in agdr_data['L'][:101]]
markevery = 5
plt.plot(agdr_data['iter'][:101], y, label=labels[0], lw=3, color=colors[0], marker = markers[0], markevery = markevery, markersize = 12, markerfacecolor = 'white', markeredgewidth = 2)

# AC-PGM
y = [1/x for x in ac_pgm_data['Step'][:101]]
markevery = 6
plt.plot(ac_pgm_data['iter'][:101], y, label=labels[1], lw=3, color=colors[1], marker = markers[1], markevery = markevery, markersize = 12, markerfacecolor = 'white', markeredgewidth = 2)

# AdaPGNC-original
y = [x for x in adgd_origin_data['Step'][:101]]
ylim = max(adgd_origin_data['Step'][:101])
markevery = 7
plt.plot(adgd_origin_data['iter'][:101], y, label=labels[2], lw=3, color=colors[2], marker = markers[2], markevery = markevery, markersize = 12, markerfacecolor = 'white', markeredgewidth = 2)

# AdaPGNC-original
y = [x for x in adgd_ocilate_data['Step'][:101]]
ylim = max(max(adgd_ocilate_data['Step'][:101]), ylim)
markevery = 8
plt.plot(adgd_ocilate_data['iter'][:101], y, label=labels[3], lw=3, color=colors[3], marker = markers[3], markevery = markevery, markersize = 12, markerfacecolor = 'white', markeredgewidth = 2)


plt.xlabel("Iteration")
plt.ylabel(r'Step size $\lambda_k$')
plt.title(title)
plt.xlim(0, 100) 
plt.ylim(0, ylim+1)
plt.legend(fontsize=24)
plt.gcf().set_size_inches(10, 8)  

#  Save as pdf
plt.savefig(
    "D:/CodeThings/AdaPGNC/Classification+Autoencoder+Matrix/plots/ae-iteration-stepsize.pdf",   
    format="pdf",  
    bbox_inches="tight",  
    pad_inches=0.05,  
    dpi=600,  
)
plt.tight_layout()
plt.show()

# # iteration-fun
# for df, marker, label, color in zip(datas, markers, labels,colors):
#     y = [min(df['obj'][:i+1]) for i in range(len(df['obj']))]
#     markevery = max(1, len(df) // 20)
#     plt.plot(df['iter'], y, marker=marker,label=label, lw=3, markevery=markevery, color=color, markersize=12)
# plt.xlabel('Iteration')
# plt.ylabel(r'Function value $f(x)$')
# plt.yscale('log')
# plt.title(title)
# plt.legend()
# plt.tight_layout()
# plt.show()


# # iteration-grad

# for df, marker, label, color in zip(datas, markers, labels, colors):
#     y = [min(df['gradnorm'][:i+1]) for i in range(len(df['gradnorm']))]
#     markevery = max(1, len(df) // 20)
#     plt.plot(df['iter'], y, marker=marker,label=label, lw=3, markevery=markevery, color=color, markersize=12)
# plt.xlabel('Iteration')
# plt.ylabel(r'Gradient Norm $\|\nabla f(x^k)\|$')
# plt.yscale('log')
# plt.title(title)
# plt.legend()
# plt.tight_layout()
# plt.show()


# # grad-grad 
# for df, marker, label, color in zip(datas, markers, labels,colors):
#     y = [min(df['gradnorm'][:i+1]) for i in range(len(df['gradnorm']))]
#     markevery = max(1, len(df) // 20)
#     plt.plot(df['grad'], y, marker=marker,label=label, lw=3, markevery=markevery, color=color, markersize=12)
# plt.xlabel(r'$\# \nabla f(x^k)$')
# plt.ylabel(r'The evaluation number of $\nabla f(x^k)$')
# plt.yscale('log')
# plt.title(title)
# plt.legend()
# plt.tight_layout()
# plt.show()
