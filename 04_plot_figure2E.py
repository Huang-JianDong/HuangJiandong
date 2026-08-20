import os
import shutil

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter


def setup_fonts():
    font_names = [f.name for f in fm.fontManager.ttflist]
    target_font = 'Times New Roman' if 'Times New Roman' in font_names else 'serif'
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [target_font],
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'pdf.fonttype': 42,
        'axes.labelsize': 14,
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'legend.fontsize': 12
    })
    plt.rcParams['svg.fonttype'] = 'none'   # 保留为 <text> 元素，可编辑


setup_fonts()

SAVE_DIR = "Figure_2_2D_Masterpiece"
os.makedirs(SAVE_DIR, exist_ok=True)

MORANDI = {
    'gpat': '#B56576',
    'gblup': '#9AA5B1',
    'transformer': '#D08C7A',
    'sage': '#8E9775',
    'sage_dark': '#6F765F',
    'dark': '#4F4A45',
    'bg': '#F7F3EF'
}

REAL_SCALING_PATH = os.path.join("06_Scaling_Law_Results", "scaling_law_results_MSE_Detailed.csv")
VARIANT_SCALING_PATH = os.path.join("06_Scaling_Law_Results", "scaling_law_variants.csv")
MANUSCRIPT_FIG_DIR = os.path.join("..", "g-pat_2026-0226", "G-PAT_figures")


def format_percent_two_decimals(x, pos):
    return f"{x:.2f}%"


def format_two_decimals(x, pos):
    return f"{x:.2f}"


def format_percent_integer(x, pos):
    return f"{int(round(x))}%"


def load_real_small_sample_data():
    if not os.path.exists(REAL_SCALING_PATH):
        raise FileNotFoundError(f"[!] 找不到真实小样本结果文件: {REAL_SCALING_PATH}")

    df_main = pd.read_csv(REAL_SCALING_PATH).sort_values('N_Samples').copy()
    max_n = df_main['N_Samples'].max()

    records = []
    for _, row in df_main.iterrows():
        frac = row['N_Samples'] / max_n * 100.0
        records.append({
            'N_Samples': row['N_Samples'],
            'Data_Fraction': frac,
            'Model': 'Ours (G-PAT)',
            'PCC': row['Final_GPAT_PCC']
        })
        records.append({
            'N_Samples': row['N_Samples'],
            'Data_Fraction': frac,
            'Model': 'Additive ridge',
            'PCC': row['GBLUP_PCC']
        })

    if os.path.exists(VARIANT_SCALING_PATH):
        df_var = pd.read_csv(VARIANT_SCALING_PATH)
        df_var = df_var[df_var['Model'] == 'Standard Transformer'].copy()
        if not df_var.empty:
            df_var = df_var.sort_values('N_Samples')
            for _, row in df_var.iterrows():
                frac = row['N_Samples'] / max_n * 100.0
                records.append({
                    'N_Samples': row['N_Samples'],
                    'Data_Fraction': frac,
                    'Model': 'Standard Transformer',
                    'PCC': row['PCC']
                })

    df_plot = pd.DataFrame(records)
    order = ['Ours (G-PAT)', 'Additive ridge', 'Standard Transformer']
    df_plot['Model'] = pd.Categorical(df_plot['Model'], categories=order, ordered=True)
    return df_plot.sort_values(['Model', 'N_Samples'])


def plot_small_sample_robustness(df_plot):
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor(MORANDI['bg'])

    palette = {
        'Ours (G-PAT)': MORANDI['gpat'],
        'Additive ridge': MORANDI['gblup'],
        'Standard Transformer': MORANDI['transformer']
    }
    markers = {
        'Ours (G-PAT)': 'o',
        'Additive ridge': 'D',
        'Standard Transformer': 's'
    }

    present_models = [m for m in ['Ours (G-PAT)', 'Additive ridge', 'Standard Transformer'] if m in df_plot['Model'].astype(str).unique()]

    for model in present_models:
        sub = df_plot[df_plot['Model'].astype(str) == model].sort_values('N_Samples')
        ax.plot(
            sub['Data_Fraction'], sub['PCC'],
            color=palette[model], linewidth=2.6,
            marker=markers[model], markersize=7.5,
            markerfacecolor='white', markeredgewidth=1.8,
            label=model, zorder=3
        )
        for _, row in sub.iterrows():
            fw = 'bold' if model == 'Ours (G-PAT)' else 'normal'
            ax.text(
                row['Data_Fraction'], row['PCC'] + 0.006,
                f"{row['PCC']:.3f}",
                ha='center', va='bottom', fontsize=10,
                color=palette[model], fontweight=fw
            )

    min_frac = df_plot['Data_Fraction'].min()
    ax.axvspan(min_frac - 2.5, min_frac + 3.0, color='#C9C1B7', alpha=0.18, zorder=0)
    ax.text(min_frac + 0.2, df_plot['PCC'].max() + 0.012, "Extreme few-shot",
            ha='left', va='bottom', fontsize=11.5, color=MORANDI['dark'], fontweight='bold')

    gpat = df_plot[df_plot['Model'].astype(str) == 'Ours (G-PAT)'].sort_values('N_Samples')
    gblup = df_plot[df_plot['Model'].astype(str) == 'Additive ridge'].sort_values('N_Samples')
    if len(gpat) == len(gblup) and not gpat.empty:
        mid_idx = min(2, len(gpat) - 1)
        gap = gpat.iloc[mid_idx]['PCC'] - gblup.iloc[mid_idx]['PCC']
        ax.annotate(
            f"G-PAT and additive ridge\n(Δ={gap:+.3f})",
            xy=(gpat.iloc[mid_idx]['Data_Fraction'], gpat.iloc[mid_idx]['PCC']),
            xytext=(56, gpat.iloc[mid_idx]['PCC'] + 0.05),
            textcoords='data',
            arrowprops=dict(arrowstyle='->', color=MORANDI['gpat'], lw=1.3),
            fontsize=11, color=MORANDI['dark'],
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2.0)
        )

    xticks = list(df_plot['Data_Fraction'].round(1).unique())
    xtick_labels = [f"{int(round(x))}%" if abs(x - round(x)) < 0.2 else f"{x:.1f}%" for x in xticks]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labels)
    ax.set_xlim(min(xticks) - 3, max(xticks) + 3)
    ax.set_ylim(df_plot['PCC'].min() - 0.03, df_plot['PCC'].max() + 0.06)

    ax.set_xlabel("Training data fraction within development pool", fontweight='bold')
    ax.set_ylabel("Predictive Accuracy (PCC)", fontweight='bold')
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#D8D2CA')
    ax.text(0.98, 0.04, 'Real experimental results only', transform=ax.transAxes,
            va='bottom', ha='right', fontsize=10.2, color=MORANDI['dark'])

    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Fig2E_Small_Sample_Robustness.svg"))
    plt.close()


def copy_to_manuscript(fig_name):
    os.makedirs(MANUSCRIPT_FIG_DIR, exist_ok=True)
    src = os.path.join(SAVE_DIR, fig_name)
    dst = os.path.join(MANUSCRIPT_FIG_DIR, fig_name)
    shutil.copy2(src, dst)


def plot_adaptive_gate_scaling():
    df = pd.read_csv(REAL_SCALING_PATH).sort_values('N_Samples').copy()
    max_n = df['N_Samples'].max()
    df['Data_Fraction'] = df['N_Samples'] / max_n * 100.0
    df['PCC_Gap'] = df['Final_GPAT_PCC'] - df['GBLUP_PCC']

    fig, axes = plt.subplots(
        1, 3, figsize=(14.2, 4.6),
        gridspec_kw={'width_ratios': [1, 1, 1]}
    )
    fig.patch.set_facecolor('white')

    for ax in axes:
        ax.set_facecolor(MORANDI['bg'])
        ax.grid(True, linestyle='--', alpha=0.22)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.xaxis.set_major_formatter(FuncFormatter(format_percent_integer))
        ax.yaxis.set_major_formatter(FuncFormatter(format_two_decimals))
    for panel_label, ax in zip("abc", axes):
        ax.text(-0.16, 1.05, panel_label, transform=ax.transAxes,
                fontsize=17, fontweight='bold', va='top', ha='left')

    # Panel A: PCC scaling
    ax = axes[0]
    ax.plot(df['Data_Fraction'], df['GBLUP_PCC'], color=MORANDI['gblup'], linewidth=2.4,
            marker='D', markersize=6.8, markerfacecolor='white', markeredgewidth=1.5, label='Additive ridge', zorder=3)
    ax.plot(df['Data_Fraction'], df['Final_GPAT_PCC'], color=MORANDI['gpat'], linewidth=2.8,
            marker='o', markersize=7.2, markerfacecolor='white', markeredgewidth=1.7, label='G-PAT', zorder=4)
    for _, row in df.iterrows():
        ax.text(row['Data_Fraction'], row['Final_GPAT_PCC'] + 0.0052, f"{row['Final_GPAT_PCC']:.3f}",
                ha='center', va='bottom', fontsize=9.5, color=MORANDI['gpat'], fontweight='bold')
    ax.set_ylabel("Predictive Accuracy (PCC)", fontweight='bold')
    ax.set_xlabel("Training data fraction", fontweight='bold')
    ax.set_xticks(df['Data_Fraction'])
    ax.set_ylim(min(df['GBLUP_PCC'].min(), df['Final_GPAT_PCC'].min()) - 0.02,
                max(df['GBLUP_PCC'].max(), df['Final_GPAT_PCC'].max()) + 0.03)
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#D8D2CA')

    # Panel B: VarRatio scaling
    ax = axes[1]
    ax.plot(df['Data_Fraction'], df['GBLUP_VarRatio'], color=MORANDI['gblup'], linewidth=2.4,
            marker='D', markersize=6.8, markerfacecolor='white', markeredgewidth=1.5, label='Additive ridge', zorder=3)
    ax.plot(df['Data_Fraction'], df['Final_GPAT_VarRatio'], color=MORANDI['gpat'], linewidth=2.8,
            marker='o', markersize=7.2, markerfacecolor='white', markeredgewidth=1.7, label='G-PAT', zorder=4)
    for _, row in df.iterrows():
        ax.text(row['Data_Fraction'], row['Final_GPAT_VarRatio'] + 0.018, f"{row['Final_GPAT_VarRatio']:.3f}",
                ha='center', va='bottom', fontsize=9.2, color=MORANDI['gpat'], fontweight='bold')
    ax.axhline(1.0, color=MORANDI['dark'], linestyle='--', linewidth=1.3, alpha=0.7, zorder=1)
    ax.text(df['Data_Fraction'].min() + 1.2, 1.018, "Ideal VarRatio = 1.0",
            fontsize=10, color=MORANDI['dark'], fontweight='bold')
    ax.set_ylabel("Variance ratio (predicted / observed)", fontweight='bold')
    ax.set_xlabel("Training data fraction", fontweight='bold')
    ax.set_xticks(df['Data_Fraction'])
    ax.set_ylim(min(df['GBLUP_VarRatio'].min(), df['Final_GPAT_VarRatio'].min()) - 0.08,
                max(df['GBLUP_VarRatio'].max(), df['Final_GPAT_VarRatio'].max()) + 0.12)
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#D8D2CA')

    # Panel C: alpha gate scaling
    ax = axes[2]
    ax.plot(df['Data_Fraction'], df['Transformer_Gate'], color=MORANDI['sage'], linewidth=2.8,
            marker='o', markersize=7.2, markerfacecolor='white', markeredgewidth=1.7, zorder=4)
    ax.fill_between(df['Data_Fraction'], df['Transformer_Gate'], df['Transformer_Gate'].min() - 0.002,
                    color=MORANDI['sage'], alpha=0.12, zorder=1)
    for _, row in df.iterrows():
        ax.text(row['Data_Fraction'], row['Transformer_Gate'] + 0.0009, f"{row['Transformer_Gate']:.3f}",
                ha='center', va='bottom', fontsize=9.3, color=MORANDI['sage_dark'])
    ax.set_ylabel(r"Fusion gate $\sigma(\alpha)$", fontweight='bold')
    ax.set_xlabel("Training data fraction", fontweight='bold')
    ax.set_xticks(df['Data_Fraction'])
    ax.set_ylim(df['Transformer_Gate'].min() - 0.004, df['Transformer_Gate'].max() + 0.006)

    plt.tight_layout(w_pad=2.0)

    fig_name = "Fig2F_Adaptive_Gate_Scaling.svg"
    plt.savefig(os.path.join(SAVE_DIR, fig_name))
    plt.savefig(os.path.join(SAVE_DIR, "Fig2F_Adaptive_Gate_Scaling.pdf"))
    plt.close()
    copy_to_manuscript("Fig2F_Adaptive_Gate_Scaling.svg")


if __name__ == "__main__":
    df_small = load_real_small_sample_data()
    plot_small_sample_robustness(df_small)
    copy_to_manuscript("Fig2E_Small_Sample_Robustness.svg")
    plot_adaptive_gate_scaling()
    print(f"[*] 基于真实结果的小样本鲁棒性图已生成：{SAVE_DIR}/Fig2E_Small_Sample_Robustness.svg")
