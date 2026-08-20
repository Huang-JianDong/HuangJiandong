import re
import warnings
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings('ignore')


def setup_fonts():
    font_names = [f.name for f in fm.fontManager.ttflist]
    target_font = 'Times New Roman'
    if target_font not in font_names:
        target_font = 'DejaVu Serif' if 'DejaVu Serif' in font_names else 'serif'
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [target_font],
        'pdf.fonttype': 42,
        'axes.unicode_minus': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'axes.labelsize': 14,
        'axes.titlesize': 15,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12
    })


setup_fonts()
sns.set_theme(style="whitegrid", rc={'font.family': 'serif', 'font.serif': plt.rcParams['font.serif']})

SCRIPT_DIR = Path(__file__).resolve().parent
SAVE_DIR = SCRIPT_DIR / "Figure_3_Variance_Calibration"
SAVE_DIR.mkdir(exist_ok=True)

MORANDI = {
    'rose': '#D9827C',
    'blue': '#778AAD',
    'sage': '#8E9775',
    'sand': '#D4A373',
    'grey': '#A9B2C3',
    'dark': '#4F4A45',
    'truth': '#7F7F7F',
    'soft_red': '#C98F8A',
    'soft_blue': '#8FA1BF'
}


def clean_model_name(name):
    name = str(name)
    name = re.sub(r'\s*\d{4}\s*', '', name)
    name = re.sub(r'\s*\([^)]*\)', '', name)
    name = name.replace("_", " ").strip()
    if "RetrievalAttention" in name:
        return "RetrievalAttn"
    if "Memorizing" in name:
        return "Memorizing Trans"
    if "ST MoE" in name or "ST_MoE" in name:
        return "ST MoE"
    return name


def compute_pcc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return np.corrcoef(y_true, y_pred)[0, 1]


def load_gpat_summary():
    pred_path = SCRIPT_DIR / "GPAT_v6_Final_Results" / "predictions" / "all_folds_predictions_S1_vs_S2.csv"
    df = pd.read_csv(pred_path).dropna()
    y_true = df['True_Value'].to_numpy()
    s1 = df['Pred_Stage1'].to_numpy()
    s2 = df['Pred_Stage2'].to_numpy()

    stage1_var = np.var(s1) / (np.var(y_true) + 1e-8)
    stage2_var = np.var(s2) / (np.var(y_true) + 1e-8)
    stage1_pcc = compute_pcc(y_true, s1)
    stage2_pcc = compute_pcc(y_true, s2)

    summary = {
        'Model': 'Ours (G-PAT)',
        'Stage1_PCC': stage1_pcc,
        'Stage2_PCC': stage2_pcc,
        'PCC_Boost': stage2_pcc - stage1_pcc,
        'Stage1_VarRatio': stage1_var,
        'Stage2_VarRatio': stage2_var,
        'Var_Delta': stage2_var - stage1_var,
        'Dist_Improve': abs(stage1_var - 1.0) - abs(stage2_var - 1.0)
    }
    preds = {'True': y_true, 'S1': s1, 'S2': s2}
    return summary, preds


def load_variant_summary():
    path = SCRIPT_DIR / "09_Universal_Benchmark_Results" / "universal_enhancement_benchmark_GPAT.csv"
    df = pd.read_csv(path)
    df['Model'] = df['Model'].apply(clean_model_name)
    df = df.rename(columns={
        'E2E_PCC': 'Stage1_PCC',
        'GPAT_PCC': 'Stage2_PCC',
        'E2E_VarRatio': 'Stage1_VarRatio',
        'GPAT_VarRatio': 'Stage2_VarRatio'
    })
    df['Var_Delta'] = df['Stage2_VarRatio'] - df['Stage1_VarRatio']
    df['Dist_Improve'] = np.abs(df['Stage1_VarRatio'] - 1.0) - np.abs(df['Stage2_VarRatio'] - 1.0)
    return df


def choose_best_models(df_summary):
    candidates = df_summary[
        (df_summary['Model'] != 'Ours (G-PAT)') &
        (df_summary['Dist_Improve'] > 0) &
        (df_summary['Stage2_PCC'] >= 0.78)
    ].copy()
    candidates = candidates.sort_values(['Dist_Improve', 'Stage2_PCC'], ascending=[False, False])
    selected = candidates['Model'].head(5).tolist()
    return selected + ['Ours (G-PAT)']


def choose_edge_models(df_summary):
    edge = df_summary[df_summary['Model'] != 'Ours (G-PAT)'].copy()
    edge = edge.sort_values(['Dist_Improve', 'PCC_Boost'], ascending=[True, True])
    return edge['Model'].head(3).tolist()


def add_bar_labels(ax, offset=0.025):
    for patch in ax.patches:
        height = patch.get_height()
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            height + offset,
            f"{height:.2f}",
            ha='center',
            va='bottom',
            fontsize=12.5,
            color=MORANDI['dark']
        )


def plot_3a_gpat_distribution(gpat_preds):
    print("[*] 绘制 Fig 3A: G-PAT 两阶段分布修复图...")
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    sns.kdeplot(gpat_preds['True'], color=MORANDI['truth'], linewidth=2.2, fill=True, alpha=0.22, ax=ax,
                label='Ground Truth')
    sns.kdeplot(gpat_preds['S1'], color=MORANDI['blue'], linewidth=2.4, linestyle='--', ax=ax,
                label='Stage 1')
    sns.kdeplot(gpat_preds['S2'], color=MORANDI['rose'], linewidth=2.6, ax=ax,
                label='Stage 2')

    ax.set_xlabel("Phenotype Value", fontweight='bold', fontsize=18)
    ax.set_ylabel("Density", fontweight='bold', fontsize=18)
    ax.tick_params(axis='both', labelsize=16)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 1e3:.2f}"))
    ax.text(0.01, 1.02, r"$10^{-3}$", transform=ax.transAxes,
            ha='left', va='bottom', fontsize=15, color=MORANDI['dark'])
    ax.legend(frameon=False, loc='upper left', fontsize=16)
    sns.despine()
    plt.tight_layout()
    fig.savefig(SAVE_DIR / "Fig3A_GPAT_Distribution_Recovery.svg")
    plt.close(fig)


def plot_3b_best_models(df_summary):
    print("[*] 绘制 Fig 3B: 最佳恢复模型分组柱状图...")
    selected = choose_best_models(df_summary)
    df_sub = df_summary[df_summary['Model'].isin(selected)].copy()
    order = [m for m in selected if m in df_sub['Model'].tolist()]
    df_sub['Model'] = pd.Categorical(df_sub['Model'], categories=order, ordered=True)
    df_sub = df_sub.sort_values('Model')

    df_melt = df_sub.melt(
        id_vars='Model',
        value_vars=['Stage1_VarRatio', 'Stage2_VarRatio'],
        var_name='Stage',
        value_name='VarRatio'
    )
    df_melt['Stage'] = df_melt['Stage'].map({
        'Stage1_VarRatio': 'End-to-End',
        'Stage2_VarRatio': 'Two-Stage'
    })

    fig, ax = plt.subplots(figsize=(9.8, 5.5))
    sns.barplot(
        data=df_melt, x='Model', y='VarRatio', hue='Stage', order=order,
        palette=[MORANDI['blue'], MORANDI['rose']], edgecolor='white', ax=ax
    )
    add_bar_labels(ax)
    ax.axhline(1.0, color=MORANDI['dark'], linestyle='--', linewidth=1.8)
    ax.set_ylabel("Variance Ratio (Pred / True)", fontweight='bold', fontsize=16)
    ax.set_xlabel("")
    ax.set_ylim(0, max(1.18, df_melt['VarRatio'].max() + 0.16))
    ax.tick_params(axis='both', labelsize=14)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=12, ha='center')
    for label in ax.get_xticklabels():
        if 'Ours' in label.get_text():
            label.set_color(MORANDI['rose'])
            label.set_fontweight('bold')
    legend = ax.legend(
        title=None,
        frameon=True,
        loc='lower center',
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        fontsize=14
    )
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor('#D8D2CA')
    sns.despine()
    plt.tight_layout()
    fig.savefig(SAVE_DIR / "Fig3B_Best_Recovery_GroupedBar.svg")
    plt.close(fig)


def plot_3c_all_models_improvement(df_summary):
    print("[*] 绘制 Fig 3C: 全模型方差校准收益排序图...")
    df_plot = df_summary.copy().sort_values('Dist_Improve', ascending=True).reset_index(drop=True)
    colors = [MORANDI['soft_blue'] if x < 0 else MORANDI['sage'] for x in df_plot['Dist_Improve']]

    fig, ax = plt.subplots(figsize=(8.8, 9.6))
    ax.barh(df_plot['Model'], df_plot['Dist_Improve'], color=colors, edgecolor='white')
    ax.axvline(0, color=MORANDI['dark'], linewidth=1.6)
    ax.set_xlabel("Improvement Toward Ideal Variance Ratio", fontweight='bold')
    ax.set_ylabel("")

    for i, (_, row) in enumerate(df_plot.iterrows()):
        x = row['Dist_Improve']
        ha = 'left' if x >= 0 else 'right'
        offset = 0.008 if x >= 0 else -0.008
        ax.text(x + offset, i, f"{x:+.2f}", va='center', ha=ha, fontsize=10.5, color=MORANDI['dark'])

    for label in ax.get_yticklabels():
        if 'Ours' in label.get_text():
            label.set_color(MORANDI['rose'])
            label.set_fontweight('bold')

    sns.despine(left=False, bottom=False)
    plt.tight_layout()
    fig.savefig(SAVE_DIR / "Fig3C_All_Models_Improvement.svg")
    plt.close(fig)


def plot_3d_tradeoff(df_summary):
    print("[*] 绘制 Fig 3D: 方差修复与 PCC 变化的权衡散点图...")
    fig, ax = plt.subplots(figsize=(8.6, 6.5))

    def quadrant_color(row):
        if row['Dist_Improve'] >= 0 and row['PCC_Boost'] >= 0:
            return MORANDI['sage']
        if row['Dist_Improve'] >= 0 and row['PCC_Boost'] < 0:
            return MORANDI['sand']
        if row['Dist_Improve'] < 0 and row['PCC_Boost'] >= 0:
            return MORANDI['soft_blue']
        return MORANDI['grey']

    colors = df_summary.apply(quadrant_color, axis=1)
    sizes = np.where(df_summary['Model'] == 'Ours (G-PAT)', 165, 115)

    ax.scatter(df_summary['Dist_Improve'], df_summary['PCC_Boost'], s=sizes, c=colors, edgecolor='white', linewidth=1.2)
    ax.axhline(0, color=MORANDI['dark'], linewidth=1.4, linestyle='--')
    ax.axvline(0, color=MORANDI['dark'], linewidth=1.4, linestyle='--')

    annotate_models = choose_best_models(df_summary)[:-1] + choose_edge_models(df_summary) + ['Ours (G-PAT)']
    for model in annotate_models:
        row = df_summary[df_summary['Model'] == model]
        if row.empty:
            continue
        row = row.iloc[0]
        ax.text(row['Dist_Improve'] + 0.004, row['PCC_Boost'] + 0.0008, model, fontsize=15, color=MORANDI['dark'])

    ax.set_xlabel("Improvement Toward Ideal Variance Ratio", fontweight='bold', fontsize=18)
    ax.set_ylabel("PCC Change After Two-Stage", fontweight='bold', fontsize=18)
    ax.tick_params(axis='both', labelsize=16)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 1e3:.2f}"))
    ax.text(0.01, 1.02, r"$10^{-3}$", transform=ax.transAxes,
            ha='left', va='bottom', fontsize=15, color=MORANDI['dark'])
    sns.despine()
    plt.tight_layout()
    fig.savefig(SAVE_DIR / "Fig3D_Tradeoff_Scatter.svg")
    plt.close(fig)


if __name__ == "__main__":
    df_summary = load_variant_summary()
    gpat_summary, gpat_preds = load_gpat_summary()
    df_summary = pd.concat([df_summary, pd.DataFrame([gpat_summary])], ignore_index=True)

    plot_3a_gpat_distribution(gpat_preds)
    plot_3b_best_models(df_summary)
    plot_3c_all_models_improvement(df_summary)
    plot_3d_tradeoff(df_summary)
    print(f"[*] Figure 3 新版已生成至 {SAVE_DIR}/")
