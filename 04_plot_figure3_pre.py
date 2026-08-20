import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib import patches
import matplotlib.font_manager as fm
import os
import glob
import re
import warnings

warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', message='.*meta NOT subset.*')
warnings.filterwarnings('ignore', message='.*not a subset.*')


# ================= 1. 全局样式 =================
def setup_fonts():
    font_names = [f.name for f in fm.fontManager.ttflist]
    target_font = 'Times New Roman'
    if target_font not in font_names:
        target_font = 'DejaVu Serif' if 'DejaVu Serif' in font_names else 'serif'
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': [target_font], 'pdf.fonttype': 42,
        'axes.unicode_minus': False,
        'axes.labelsize': 22,
        'axes.titlesize': 22,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 20,
    })


setup_fonts()

SAVE_DIR = "Figure_3_Supplementary"
os.makedirs(SAVE_DIR, exist_ok=True)

CATEGORY_PALETTE = {
    'Traditional': '#A9B2C3', 'Machine Learning': '#F4B183',
    'Sparse Attention': '#8EB89B', 'Routing MoE': '#DDE290',
    'Memory': '#B0A0C5', 'Hybrid SSM': '#D7817A',
    'Standard Transformer': '#E74C3C', 'Ours (G-PAT)': '#C00000',
    'Ground Truth': '#7F7F7F'
}

MODEL_CATEGORIES = {
    'GBLUP': 'Traditional', 'ElasticNet': 'Traditional', 'Lasso': 'Traditional',
    'Linear SVR': 'Machine Learning', 'Random Forest': 'Machine Learning',
    'LightGBM': 'Machine Learning', 'SNN': 'Machine Learning', 'CNN': 'Machine Learning',
    'FlashAttention2': 'Sparse Attention', 'H2O': 'Sparse Attention',
    'StreamingLLM': 'Sparse Attention', 'DuoAttention': 'Sparse Attention',
    'Quest': 'Sparse Attention',
    'ST MoE': 'Routing MoE', 'BiFormer': 'Routing MoE',
    'Mixture of Depths': 'Routing MoE', 'OLMoE': 'Routing MoE', 'JetMoE': 'Routing MoE',
    'Memorizing Trans': 'Memory', 'LongNet': 'Memory', 'Ring Attention': 'Memory',
    'Titans': 'Memory', 'RetrievalAttn': 'Memory',
    'EdgeNeXt': 'Hybrid SSM', 'UniFormer': 'Hybrid SSM', 'Griffin': 'Hybrid SSM',
    'Hymba': 'Hybrid SSM', 'Samba': 'Hybrid SSM', 'StandardViT': 'Hybrid SSM',
    'Standard Transformer': 'Standard Transformer'
}

# 与 Figure 2 柱状图完全一致的模型排序
MODEL_ORDER = [
    'GBLUP', 'Lasso', 'ElasticNet', 'CNN DeepGS', 'Linear SVR',
    'Memorizing Trans', 'Random Forest', 'LightGBM', 'SNN MLP', 'H2O',
    'DuoAttention', 'StreamingLLM', 'Quest', 'FlashAttention2', 'BiFormer',
    'JetMoE', 'Mixture of Depths', 'OLMoE', 'ST MoE', 'RetrievalAttn',
    'LongNet', 'Titans', 'Ring Attention', 'Griffin', 'EdgeNeXt',
    'Samba', 'Hymba', 'UniFormer', 'Ours (G-PAT)'
]


def clean_model_name(name):
    name = str(name)
    name = re.sub(r'\s*\d{4}\s*', '', name)
    name = re.sub(r'\s*$$[^)]*$$', '', name)
    name = name.replace("_", " ").strip()
    if "GBLUP" in name: return "GBLUP"
    if "Lasso" in name: return "Lasso"
    if "StandardViT1D" in name: return "StandardViT"
    if "RetrievalAttention" in name: return "RetrievalAttn"
    if "Transformer" in name and "Standard" not in name and "Memorizing" not in name:
        return "Standard Transformer"
    return name


def resolve_model(name, available):
    """在 available 集合中查找 name, 支持常见变体。"""
    if name in available:
        return name
    alts = [
        name.replace(' ', '_'), name.replace('_', ' '),
        name.replace('Trans', 'Transformer'),
        name.replace('Transformer', 'Trans'),
    ]
    for a in alts:
        if a in available:
            return a
    for m in available:
        if name.lower() in m.lower() or m.lower() in name.lower():
            return m
    return None


# ================= 2. 统一加载预测数据 (Fold 1, E2E + Cal) =================
def load_all_predictions():
    print("[*] 加载 Fold 1 预测数据 (E2E + Calibrated)...")
    pred_e2e, pred_cal = {}, {}

    v6_path = "GPAT_v6_Final_Results/predictions/all_folds_predictions_S1_vs_S2.csv"
    if os.path.exists(v6_path):
        df = pd.read_csv(v6_path)
        df_f1 = df[df['Fold'] == 1]
        for stage, target in [('e2e', 'Pred_Stage1'), ('cal', 'Pred_Stage2')]:
            entry = {'y_true': df_f1['True_Value'].values,
                     'y_pred': df_f1[target].values,
                     'category': 'Ours (G-PAT)'}
            (pred_e2e if stage == 'e2e' else pred_cal)['Ours (G-PAT)'] = entry
        print(f"  [+] G-PAT Fold 1: {len(df_f1)} samples")

    bench_dir = "../01_Baselines_Results/predictions/"
    if os.path.exists(bench_dir):
        count = 0
        for file in glob.glob(os.path.join(bench_dir, "*_pred_true.csv")):
            m = clean_model_name(os.path.basename(file).replace("_pred_true.csv", ""))
            if "G-ViT" in m or "G-PAT" in m or "Transformer" in m:
                continue
            tmp = pd.read_csv(file)
            if 'Fold' in tmp.columns:
                tmp = tmp[tmp['Fold'] == 1]
            tmp = tmp.rename(columns={'y_true': 'True_Value', 'y_pred': 'Pred_Value'})
            tmp = tmp.dropna(subset=['True_Value', 'Pred_Value'])
            entry = {'y_true': tmp['True_Value'].values,
                     'y_pred': tmp['Pred_Value'].values,
                     'category': MODEL_CATEGORIES.get(m, 'Machine Learning')}
            pred_e2e[m] = entry
            pred_cal[m] = entry  # 传统模型: E2E = Cal
            count += 1
        print(f"  [+] 传统/ML 基线: {count} models")

    trans_path = "../02_Variants_Results/comparative_predictions.csv"
    if os.path.exists(trans_path):
        df_tp = pd.read_csv(trans_path)
        df_e = df_tp[df_tp['Strategy'] == 'MSE_End2End'].copy()
        if 'Fold' in df_e.columns:
            df_e = df_e[df_e['Fold'] == 1]
        df_e['Model'] = df_e['Model'].apply(clean_model_name)
        for name, grp in df_e.groupby('Model'):
            grp = grp[['True_Value', 'Pred_Value']].dropna()
            pred_e2e[name] = {
                'y_true': grp['True_Value'].values,
                'y_pred': grp['Pred_Value'].values,
                'category': MODEL_CATEGORIES.get(name, 'Hybrid SSM')
            }
        print(f"  [+] Transformer E2E Fold 1: loaded")

    combined_csv = "09_Universal_Benchmark_Results/predictions/all_models_predictions_combined.csv"
    if os.path.exists(combined_csv):
        df_all = pd.read_csv(combined_csv)
        mc = next((c for c in ['Model', 'model', 'Model_Name', 'model_name']
                    if c in df_all.columns), None)
        tc = next((c for c in ['True_Value', 'true_value', 'True', 'y_true']
                    if c in df_all.columns), None)
        cc = next((c for c in ['Pred_Stage2', 'GPAT_Pred', 'Pred_Calibrated',
                                'Pred_2S', 'pred_cal', 'Calibrated']
                    if c in df_all.columns), None)
        if all([mc, tc, cc]):
            for name, grp in df_all.groupby(mc):
                pred_cal[name] = {
                    'y_true': grp[tc].dropna().values,
                    'y_pred': grp[cc].dropna().values,
                    'category': MODEL_CATEGORIES.get(name, 'Hybrid SSM')
                }
            print(f"  [+] Transformer Calibrated (combined): loaded")
    elif os.path.exists(trans_path):
        df_tp = pd.read_csv(trans_path)
        strats = [s for s in df_tp['Strategy'].unique()
                  if 'End2End' not in str(s) and 'E2E' not in str(s)]
        strat = strats[0] if strats else 'MSE_End2End'
        df_c = df_tp[df_tp['Strategy'] == strat].copy()
        if 'Fold' in df_c.columns:
            df_c = df_c[df_c['Fold'] == 1]
        df_c['Model'] = df_c['Model'].apply(clean_model_name)
        for name, grp in df_c.groupby('Model'):
            grp = grp[['True_Value', 'Pred_Value']].dropna()
            pred_cal[name] = {
                'y_true': grp['True_Value'].values,
                'y_pred': grp['Pred_Value'].values,
                'category': MODEL_CATEGORIES.get(name, 'Hybrid SSM')
            }
        print(f"  [+] Transformer Cal (回退): {strat}")

    for name in pred_e2e:
        if name not in pred_cal:
            pred_cal[name] = pred_e2e[name]

    print(f"  [+] E2E: {len(pred_e2e)}, Cal: {len(pred_cal)}")
    return pred_e2e, pred_cal


# ================= 3. Fig 3A: 各指标维度冠军分布对比 =================
def select_metric_champions(df_metrics):
    c = {}
    c['Best PCC'] = df_metrics.loc[df_metrics['PCC'].idxmax(), 'Model']
    c['Best CCC'] = df_metrics.loc[df_metrics['CCC'].idxmax(), 'Model']
    c['Best VarRatio'] = df_metrics.loc[
        abs(df_metrics['VarRatio'] - 1.0).idxmin(), 'Model']
    c['Best Recall'] = df_metrics.loc[df_metrics['Recall'].idxmax(), 'Model']
    c['Best MSE'] = df_metrics.loc[df_metrics['MSE'].idxmin(), 'Model']
    if 'CPQ' in df_metrics.columns and df_metrics['CPQ'].notna().any():
        c['Best CPQ'] = df_metrics.loc[df_metrics['CPQ'].idxmax(), 'Model']
    return c


def plot_best_per_metric(df_metrics, pred_dict, mode="E2E"):
    suffix = "E2E" if mode == "E2E" else "Cal"
    print(f"[*] 绘制 Fig 3A ({suffix}): 各指标维度冠军分布对比...")

    champions = select_metric_champions(df_metrics)
    for dim, model in champions.items():
        row = df_metrics[df_metrics['Model'] == model].iloc[0]
        print(f"    {dim}: {model} (PCC={row['PCC']:.3f}, CPQ={row['CPQ']:.3f})")

    dim_colors = {
        'Best PCC': '#2980B9', 'Best CCC': '#1ABC9C',
        'Best VarRatio': '#27AE60', 'Best Recall': '#E67E22',
        'Best MSE': '#8E44AD', 'Best CPQ': '#C0392B',
        'Ours (G-PAT)': '#C00000', 'Ground Truth': '#7F7F7F',
    }
    dim_linestyles = {
        'Best PCC': '--', 'Best CCC': '-.',
        'Best VarRatio': '-.', 'Best Recall': ':',
        'Best MSE': (0, (5, 5)), 'Best CPQ': (0, (3, 5, 1, 5)),
        'Ours (G-PAT)': '-', 'Ground Truth': '-',
    }

    fig, ax = plt.subplots(figsize=(14, 7))

    # Ground Truth
    if 'Ours (G-PAT)' in pred_dict:
        sns.kdeplot(pred_dict['Ours (G-PAT)']['y_true'],
                    color=dim_colors['Ground Truth'],
                    linewidth=2.5, linestyle='-', fill=True, alpha=0.2,
                    ax=ax, label='Ground Truth')

    model_to_dims = {}
    for dim, model in champions.items():
        model_to_dims.setdefault(model, []).append(dim)

    seen = set()
    plot_order = list(champions.items())
    if 'Ours (G-PAT)' not in champions.values():
        plot_order.append(('Ours (G-PAT)', 'Ours (G-PAT)'))

    for dim, model in plot_order:
        if model in seen or model == 'Ground Truth':
            continue
        seen.add(model)
        if model not in pred_dict:
            continue

        dims_for_model = model_to_dims.get(model, [dim])
        primary_dim = dims_for_model[0]
        for d in dims_for_model:
            if 'Best' in d:
                primary_dim = d
                break

        color = dim_colors.get(primary_dim, '#333')
        ls = dim_linestyles.get(primary_dim, '-')

        if model == 'Ours (G-PAT)':
            color, ls, lw = dim_colors['Ours (G-PAT)'], '-', 3.5
            label = 'Ours (G-PAT)'
        else:
            lw = 2.2
            dim_short = [d.replace('Best ', '') for d in dims_for_model]
            label = f"{model} ({', '.join(dim_short)})"

        sns.kdeplot(pred_dict[model]['y_pred'], color=color,
                    linewidth=lw, linestyle=ls, ax=ax, label=label)

    ax.set_xlabel("Phenotype Value", fontweight='bold', fontsize=22)
    ax.set_ylabel("Density", fontweight='bold', fontsize=22)
    ax.tick_params(axis='both', which='major', labelsize=20)

    fmt = ticker.ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.get_offset_text().set_fontsize(20)

    ax.legend(loc='upper left', frameon=True, fontsize=14,
              facecolor='white', edgecolor='#CCCCCC', ncol=1, labelspacing=0.8)

    # 【修改4】在图例下方空白处放置冠军指标
    metric_val_map = {
        'Best PCC': lambda r: f"PCC = {r['PCC']:.3f}",
        'Best CCC': lambda r: f"CCC = {r['CCC']:.3f}",
        'Best VarRatio': lambda r: f"VarRatio = {r['VarRatio']:.3f}",
        'Best Recall': lambda r: f"Recall = {r['Recall']:.1f}%",
        'Best MSE': lambda r: f"MSE = {r['MSE']:.1f}",
        'Best CPQ': lambda r: f"CPQ = {r['CPQ']:.3f}",
    }
    lines = ["Champion Metrics", "─" * 32]
    for dim, model in champions.items():
        row = df_metrics[df_metrics['Model'] == model].iloc[0]
        val_str = metric_val_map.get(dim, lambda r: "")(row)
        short = dim.replace('Best ', '')
        lines.append(f"{short:10s} → {model}")
        lines.append(f"{'':10s}   {val_str}")

    ax.text(0.02, 0.48, "\n".join(lines), transform=ax.transAxes,
            fontsize=13, va='top', ha='left', family='serif',
            bbox=dict(facecolor='white', alpha=0.88, edgecolor='#CCCCCC',
                      boxstyle='round,pad=0.5'))

    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"Fig3A_Best_Per_Metric_{suffix}.svg"))
    plt.close()


# ================= 4. Fig 3B: CPQ 雷达图 (单独刻度) =================
def plot_cpq_radar(df_metrics, top_n=6, mode="E2E"):
    suffix = "E2E" if mode == "E2E" else "Cal"
    print(f"[*] 绘制 Fig 3B ({suffix}): CPQ 雷达图 (单独刻度)...")

    sub_dims = ['Dim_Ranking', 'Dim_Width', 'Dim_Skew', 'Dim_Tail', 'Dim_Overall']
    dim_labels = ['Ranking\n(PCC)', 'Width\nFidelity', 'Skewness\nConcordance',
                  'Tail Shape\n(QSC-tail)', 'Overall Shape\n(QSC-stw)']

    df_sorted = df_metrics.sort_values('CPQ', ascending=False)
    selected = df_sorted.head(top_n)['Model'].tolist()
    if 'Ours (G-PAT)' not in selected:
        selected.append('Ours (G-PAT)')
    selected = [m for m in selected if m != 'Ground Truth']

    # 计算每个维度的范围 (用于单独刻度)
    dim_ranges = {}
    for dim in sub_dims:
        vals = df_metrics.loc[df_metrics['Model'].isin(selected), dim].dropna()
        dim_ranges[dim] = (vals.min(), vals.max())

    # 带范围的标签
    dim_labels_range = []
    for dim, label in zip(sub_dims, dim_labels):
        lo, hi = dim_ranges[dim]
        dim_labels_range.append(f"{label}\n[{lo:.2f}, {hi:.2f}]")

    n_dims = len(sub_dims)
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(11, 11), subplot_kw=dict(polar=True))
    palette = ['#C00000', '#778AAD', '#8E9775', '#D9827C',
               '#A9B2C3', '#C4A882', '#4F4A45']

    for idx, model in enumerate(selected):
        row = df_metrics[df_metrics['Model'] == model]
        if row.empty:
            continue
        row = row.iloc[0]

        # 归一化: 每个维度映射到 [0, 1]
        raw = [row[d] for d in sub_dims]
        norm = []
        for d, v in zip(sub_dims, raw):
            lo, hi = dim_ranges[d]
            nv = (v - lo) / (hi - lo) if hi - lo > 1e-10 else 0.5
            norm.append(max(0, min(1, nv)))
        norm += norm[:1]

        is_g = (model == 'Ours (G-PAT)')
        lw = 3.5 if is_g else 1.8
        alpha_fill = 0.15 if is_g else 0.0
        c = palette[idx % len(palette)]

        ax.plot(angles, norm, 'o-', linewidth=lw, color=c,
                label=f"{model} (CPQ={row['CPQ']:.3f})", markersize=7)
        if alpha_fill > 0:
            ax.fill(angles, norm, alpha=alpha_fill, color=c)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels_range, fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'],
                       fontsize=12, color='grey')
    ax.yaxis.grid(True, color='lightgrey', linestyle='-', linewidth=0.5)
    ax.xaxis.grid(True, color='lightgrey', linestyle='-', linewidth=0.5)
    ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.12),
              fontsize=14, frameon=False)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"Fig3B_CPQ_Radar_{suffix}.svg"), bbox_inches='tight')
    plt.close()


# ================= 5. Fig 3C: 全模型 True vs Predicted 散点图 =================
def build_ordered_models(df_metrics, pred_dict):
    """构建统一排序的模型列表, 避免重复。"""
    available = set(pred_dict.keys()) | set(df_metrics['Model'].values)
    ordered = []
    seen_resolved = set()

    for name in MODEL_ORDER:
        resolved = resolve_model(name, available)
        if resolved and resolved not in seen_resolved:
            ordered.append(resolved)
            seen_resolved.add(resolved)

    # 补充不在 MODEL_ORDER 中的模型
    for m in df_metrics['Model'].values:
        if m == 'Ground Truth':
            continue
        resolved = resolve_model(m, seen_resolved | available)
        if resolved and resolved not in seen_resolved:
            ordered.append(resolved)
            seen_resolved.add(resolved)

    print(f"    构建模型列表: {len(ordered)} models")
    return ordered


def plot_true_vs_pred_grid(df_metrics, pred_dict, mode="E2E"):
    suffix = "E2E" if mode == "E2E" else "Cal"
    print(f"[*] 绘制散点图 ({suffix})...")

    ordered = build_ordered_models(df_metrics, pred_dict)

    # 动态网格: 需要 ordered 个子图 + 1 个图例
    total_slots = len(ordered) + 1
    ncols = 5
    nrows = int(np.ceil(total_slots / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(24, nrows * 4.5))
    axes_flat = axes.flatten()

    all_true = []
    for m in ordered:
        if m in pred_dict:
            all_true.extend(pred_dict[m]['y_true'].tolist())
    global_lo = np.percentile(all_true, 1) * 0.95 if all_true else 100
    global_hi = np.percentile(all_true, 99) * 1.05 if all_true else 400

    for idx, model in enumerate(ordered):
        ax = axes_flat[idx]
        if model not in pred_dict:
            ax.set_visible(False)
            continue

        y_t = pred_dict[model]['y_true']
        y_p = pred_dict[model]['y_pred']
        mask = np.isfinite(y_t) & np.isfinite(y_p)
        y_t, y_p = y_t[mask], y_p[mask]

        cat = pred_dict[model].get('category',
              df_metrics[df_metrics['Model'] == model]['Category'].iloc[0]
              if model in df_metrics['Model'].values else '#888')
        color = CATEGORY_PALETTE.get(cat, '#888')
        is_g = (model == 'Ours (G-PAT)')

        ax.scatter(y_t, y_p, s=8, alpha=0.45, color=color, edgecolors='none')
        ax.plot([global_lo, global_hi], [global_lo, global_hi],
                'k--', lw=0.8, alpha=0.4)
        if len(y_t) > 2:
            z = np.polyfit(y_t, y_p, 1)
            p = np.poly1d(z)
            x_fit = np.linspace(global_lo, global_hi, 100)
            ax.plot(x_fit, p(x_fit), '-', color='#2C3E50', lw=1.8, alpha=0.8)

        ax.set_xlim(global_lo, global_hi)
        ax.set_ylim(global_lo, global_hi)
        ax.set_aspect('equal')

        tc = '#C00000' if is_g else 'black'
        ax.set_title(model, fontsize=18, fontweight='bold', color=tc, pad=5)

        row_i, col_i = idx // ncols, idx % ncols
        ax.set_xlabel('True Value' if row_i == nrows - 1 else '', fontsize=17)
        ax.set_ylabel('Predicted' if col_i == 0 else '', fontsize=17)
        ax.tick_params(labelsize=15)

    # 图例子图
    ax_leg = axes_flat[len(ordered)]
    ax_leg.axis('off')
    legend_patches = [
        patches.Patch(facecolor=CATEGORY_PALETTE[cat], label=cat)
        for cat in CATEGORY_PALETTE if cat != 'Ground Truth'
    ]
    legend_patches.append(
        Line2D([0], [0], color='#2C3E50', lw=1.8, label='Linear Fit'))
    legend_patches.append(
        Line2D([0], [0], color='black', lw=0.8, linestyle='--', label='y = x'))
    ax_leg.legend(handles=legend_patches, loc='center', frameon=True,
                  fontsize=16, facecolor='white', edgecolor='#CCCCCC',
                  labelspacing=1.2, title='Category', title_fontsize=17)

    for idx in range(len(ordered) + 1, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"FigS_Scatter_Grid_{suffix}.svg"), bbox_inches='tight')
    plt.close()


def plot_sample_overlay_curves(df_metrics, pred_dict, mode="E2E"):
    suffix = "E2E" if mode == "E2E" else "Cal"
    print(f"[*] 绘制样本级叠加曲线 ({suffix})...")

    ordered = build_ordered_models(df_metrics, pred_dict)

    total_slots = len(ordered) + 1
    ncols = 5
    nrows = int(np.ceil(total_slots / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(24, nrows * 4.5))
    axes_flat = axes.flatten()

    for idx, model in enumerate(ordered):
        ax = axes_flat[idx]
        if model not in pred_dict:
            ax.set_visible(False)
            continue

        y_t = pred_dict[model]['y_true']
        y_p = pred_dict[model]['y_pred']
        mask = np.isfinite(y_t) & np.isfinite(y_p)
        y_t, y_p = y_t[mask], y_p[mask]

        sort_idx = np.argsort(y_t)
        y_t_s, y_p_s = y_t[sort_idx], y_p[sort_idx]
        x_idx = np.arange(len(y_t_s))

        cat = pred_dict[model].get('category',
              df_metrics[df_metrics['Model'] == model]['Category'].iloc[0]
              if model in df_metrics['Model'].values else '#888')
        color = CATEGORY_PALETTE.get(cat, '#888')
        is_g = (model == 'Ours (G-PAT)')

        ax.plot(x_idx, y_t_s, color='#7F7F7F', linewidth=1.8,
                alpha=0.7, label='Ground Truth')
        ax.plot(x_idx, y_p_s, color=color,
                linewidth=2.5 if is_g else 1.5, alpha=0.85,
                label='Predicted')

        tc = '#C00000' if is_g else 'black'
        ax.set_title(model, fontsize=18, fontweight='bold', color=tc, pad=5)

        # 6 个指标放在右下角
        row_m = df_metrics[df_metrics['Model'] == model]
        if not row_m.empty:
            r = row_m.iloc[0]
            info = (f"PCC    {r['PCC']:.3f}\n"
                    f"CCC    {r['CCC']:.3f}\n"
                    f"MSE    {r['MSE']:.1f}\n"
                    f"VarR   {r['VarRatio']:.3f}\n"
                    f"Recall {r['Recall']:.1f}%\n"
                    f"CPQ    {r['CPQ']:.3f}")
            ax.text(0.97, 0.03, info, transform=ax.transAxes,
                    fontsize=14, va='bottom', ha='right',
                    family='monospace',
                    bbox=dict(facecolor='white', alpha=0.88,
                              edgecolor='#CCCCCC',
                              boxstyle='round,pad=0.4'))

        row_i, col_i = idx // ncols, idx % ncols
        ax.set_xlabel('Sample Index (sorted)' if row_i == nrows - 1 else '',
                      fontsize=17)
        ax.set_ylabel('Phenotype Value' if col_i == 0 else '', fontsize=17)
        ax.tick_params(labelsize=15)

    # 图例子图
    ax_leg = axes_flat[len(ordered)]
    ax_leg.axis('off')
    legend_elements = [
        Line2D([0], [0], color='#7F7F7F', lw=2.5, label='Ground Truth'),
        Line2D([0], [0], color='#C00000', lw=2.5, label='Predicted (G-PAT)'),
        Line2D([0], [0], color='#888', lw=2, label='Predicted (Others)'),
    ]
    ax_leg.legend(handles=legend_elements, loc='center', frameon=True,
                  fontsize=18, facecolor='white', edgecolor='#CCCCCC',
                  labelspacing=1.5)

    for idx in range(len(ordered) + 1, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"FigS_Sample_Overlay_{suffix}.svg"),
                bbox_inches='tight')
    plt.close()


# ================= 7. 附录表格 =================
def generate_appendix_tables(df_metrics_e2e, df_metrics_cal):
    print("[*] 生成附录表格...")

    cpq_cols = ['Model', 'Category', 'CPQ', 'Dim_Ranking', 'Dim_Width',
                'Dim_Skew', 'Dim_Tail', 'Dim_Overall',
                'Skew_True', 'Skew_Pred', 'Skew_Ratio',
                'QSC_raw', 'QSC_stw', 'QSC_tail_stw']
    avail = [c for c in cpq_cols if c in df_metrics_cal.columns]
    df_cpq = df_metrics_cal[avail].sort_values(
        'CPQ', ascending=False).reset_index(drop=True)
    csv_a = os.path.join(SAVE_DIR, "Table_S_CPQ_Subdimensions_Cal_Fold1.csv")
    df_cpq.to_csv(csv_a, index=False, float_format='%.4f')
    print(f"    表 A: {csv_a}")

    std_cols = ['Model', 'Category', 'PCC', 'CCC', 'MSE',
                'VarRatio', 'Recall', 'CPQ']
    for label, df_m, fname in [
        ("E2E", df_metrics_e2e, "Table_S_Metrics_E2E_Fold1.csv"),
        ("Cal", df_metrics_cal, "Table_S_Metrics_Cal_Fold1.csv")
    ]:
        avail = [c for c in std_cols if c in df_m.columns]
        df_out = df_m[avail].sort_values('PCC', ascending=False).reset_index(drop=True)
        csv_path = os.path.join(SAVE_DIR, fname)
        df_out.to_csv(csv_path, index=False, float_format='%.4f')
        print(f"    表 {label}: {csv_path}")

    # LaTeX
    for name, df_t in [("CPQ 子维度 (Cal)", df_cpq),
                        ("E2E 全指标", df_metrics_e2e[avail].sort_values(
                            'PCC', ascending=False).reset_index(drop=True)),
                        ("Cal 全指标", df_metrics_cal[avail].sort_values(
                            'PCC', ascending=False).reset_index(drop=True))]:
        cols = df_t.columns.tolist()
        print(f"\n    === {name} (LaTeX) ===")
        print(f"\\begin{{tabular}}{{l{'c' * (len(cols) - 1)}}}")
        print("\\toprule")
        print(" & ".join(cols) + " \\\\")
        print("\\midrule")
        for _, row in df_t.iterrows():
            is_g = row['Model'] == 'Ours (G-PAT)'
            cells = []
            for c in cols:
                val = row[c]
                s = f"{val:.4f}" if isinstance(val, float) else str(val)
                if is_g:
                    s = f"\\textbf{{{s}}}"
                cells.append(s)
            print(" & ".join(cells) + " \\\\")
        print("\\bottomrule")
        print("\\end{tabular}")


# ================= 8. 主函数 =================
if __name__ == "__main__":
    print("=" * 60)
    print("  Figure 3 Supplementary (E2E + Calibrated)")
    print("=" * 60)

    metrics_e2e_path = "Figure_2_2D_Masterpiece/Metrics_E2E.csv"
    metrics_cal_path = "Figure_2_2D_Masterpiece/Metrics_Calibrated.csv"

    if not os.path.exists(metrics_e2e_path) \
            or not os.path.exists(metrics_cal_path):
        print("[!] 找不到指标文件, 请先运行 04_plot_figure2.py")
        exit(1)

    df_m_e2e = pd.read_csv(metrics_e2e_path)
    df_m_cal = pd.read_csv(metrics_cal_path)
    print(f"[+] E2E: {len(df_m_e2e)}, Cal: {len(df_m_cal)}")

    pred_e2e, pred_cal = load_all_predictions()

    # ---- 校准前 (E2E) ----
    print("\n" + "=" * 60)
    print("  校准前 (E2E)")
    print("=" * 60)
    plot_best_per_metric(df_m_e2e, pred_e2e, mode="E2E")
    plot_cpq_radar(df_m_e2e, top_n=6, mode="E2E")
    plot_true_vs_pred_grid(df_m_e2e, pred_e2e, mode="E2E")
    plot_sample_overlay_curves(df_m_e2e, pred_e2e, mode="E2E")

    # ---- 校准后 (Cal) ----
    print("\n" + "=" * 60)
    print("  校准后 (Calibrated)")
    print("=" * 60)
    plot_best_per_metric(df_m_cal, pred_cal, mode="Cal")
    plot_cpq_radar(df_m_cal, top_n=6, mode="Cal")
    plot_true_vs_pred_grid(df_m_cal, pred_cal, mode="Cal")
    plot_sample_overlay_curves(df_m_cal, pred_cal, mode="Cal")

    # ---- 表格 ----
    generate_appendix_tables(df_m_e2e, df_m_cal)

    print(f"\n[*] 全部完成! 已保存至 {SAVE_DIR}/")
