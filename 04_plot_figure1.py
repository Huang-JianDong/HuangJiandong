import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import os
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, Ellipse, Polygon
import warnings

warnings.filterwarnings('ignore')


def setup_fonts():
    # 直接使用 STIXGeneral，这是 matplotlib 自带的、最兼容的类 Times 字体
    target_font = 'STIXGeneral'

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [target_font],
        'pdf.fonttype': 42,
        'axes.unicode_minus': False,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'axes.labelsize': 22,
        'axes.titlesize': 22,
        'xtick.labelsize': 22,
        'ytick.labelsize': 22,
        'legend.fontsize': 22,
        'mathtext.fontset': 'stix', # 配套使用 stix 数学字体
    })

setup_fonts()
_theme_kwargs = {"axes.grid": True, "grid.alpha": 0.3, 'font.family': 'serif',
                 'font.serif': plt.rcParams['font.serif']}
if hasattr(sns, "set_theme"):
    sns.set_theme(style="whitegrid", rc=_theme_kwargs)
else:
    sns.set(style="whitegrid", rc=_theme_kwargs)

SAVE_DIR = "Figure_1_Final"
os.makedirs(SAVE_DIR, exist_ok=True)

MORANDI = {
    'blue': '#778AAD', 'red': '#D9827C', 'green': '#8E9775', 'grey': '#A9B2C3', 'dark': '#4F4A45'
}


# ================= 2. 图 1A: 复杂度原理图 =================
def plot_1a_complexity_schematic():
    print("[*] 绘制 Fig 1A: 模型复杂度原理图...")
    fig, ax = plt.subplots(figsize=(14, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 104)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_linewidth(1.6)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Memory Footprint (relative units)", fontweight='bold', labelpad=10)
    ax.set_xticks([])
    ax.grid(axis='y', linestyle='--', alpha=0.25)

    panels = [
        {
            'x0': 0.45, 'x1': 3.75, 'title': 'GBLUP', 'subtitle': 'Genomic relationship reuse',
            'color': MORANDI['grey'], 'bg': '#ECE7E1',
            'levels': [8, 20, 30, 18], 'peak': (2.05, 30),
            'note': r'Core cost buffered by precomputed $K$',
            'complexity': r'Approx. scan cost: $\mathcal{O}(1)$',
            'bottleneck': 'Relationship matrix\nconstruction'
        },
        {
            'x0': 4.15, 'x1': 7.85, 'title': 'Transformer Self-Attention', 'subtitle': 'All token-token interactions',
            'color': MORANDI['red'], 'bg': '#F2E3DE',
            'levels': [12, 42, 96, 38], 'peak': (6.1, 96),
            'note': r'Attention map grows quadratically with token length',
            'complexity': r'Core cost: $\mathcal{O}(L^2)$',
            'bottleneck': 'Attention map\nexpansion'
        },
        {
            'x0': 8.25, 'x1': 11.55, 'title': 'LightGBM', 'subtitle': 'Feature-wise split evaluation',
            'color': MORANDI['blue'], 'bg': '#E5EBF0',
            'levels': [10, 26, 48, 16], 'peak': (9.95, 48),
            'note': r'Split search grows with features but avoids pairwise maps',
            'complexity': r'Approx. scan cost: $\mathcal{O}(L)$',
            'bottleneck': 'Histogram / split\naccumulation'
        }
    ]

    stage_labels = ['Data input', 'Core compute', 'Model body', 'Output']
    stage_offsets = [0.35, 1.1, 1.95, 2.7]

    def draw_corn(ax_, center_x, base_y, color):
        ax_.plot([center_x, center_x], [base_y - 8, base_y + 4], color=color, lw=1.8, alpha=0.9)
        ax_.add_patch(Ellipse((center_x, base_y + 8), 0.38, 8.2, facecolor=color, edgecolor='white', lw=0.8, alpha=0.6))
        for dx in [-0.22, -0.08, 0.08, 0.22]:
            ax_.add_patch(Circle((center_x + dx, base_y + 8.8 - abs(dx) * 4), 0.08,
                                 facecolor='#EAD7A4', edgecolor='white', lw=0.4, alpha=0.95))
        leaf_left = Polygon([[center_x, base_y], [center_x - 0.55, base_y - 2.5], [center_x - 0.12, base_y - 0.6]],
                            closed=True, facecolor='#A7B69A', edgecolor='white', lw=0.5, alpha=0.8)
        leaf_right = Polygon([[center_x, base_y - 0.3], [center_x + 0.6, base_y - 2.3], [center_x + 0.12, base_y - 0.7]],
                             closed=True, facecolor='#BBC7AE', edgecolor='white', lw=0.5, alpha=0.8)
        ax_.add_patch(leaf_left)
        ax_.add_patch(leaf_right)

    def draw_tokens(ax_, x_start, y_base, color):
        xs = np.linspace(x_start - 0.3, x_start + 0.3, 4)
        for x in xs:
            ax_.add_patch(Rectangle((x - 0.09, y_base - 1.6), 0.18, 3.2, facecolor=color, edgecolor='white', lw=0.5, alpha=0.75))

    def draw_attention(ax_, cx, cy, color):
        pts = [(cx - 0.35, cy + 5), (cx + 0.35, cy + 5), (cx - 0.35, cy - 5), (cx + 0.35, cy - 5)]
        for x, y in pts:
            ax_.add_patch(Circle((x, y), 0.11, facecolor=color, edgecolor='white', lw=0.4, alpha=0.9))
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                ax_.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=color, lw=0.8, alpha=0.3)

    def draw_tree(ax_, cx, y0, color):
        ax_.plot([cx, cx], [y0 - 5, y0 + 3], color=color, lw=1.6)
        ax_.plot([cx, cx - 0.45], [y0 + 1, y0 + 7], color=color, lw=1.3)
        ax_.plot([cx, cx + 0.45], [y0 + 1, y0 + 7], color=color, lw=1.3)
        ax_.plot([cx - 0.45, cx - 0.7], [y0 + 7, y0 + 11], color=color, lw=1.0)
        ax_.plot([cx - 0.45, cx - 0.2], [y0 + 7, y0 + 11], color=color, lw=1.0)
        ax_.plot([cx + 0.45, cx + 0.2], [y0 + 7, y0 + 11], color=color, lw=1.0)
        ax_.plot([cx + 0.45, cx + 0.7], [y0 + 7, y0 + 11], color=color, lw=1.0)

    for cfg in panels:
        ax.add_patch(Rectangle((cfg['x0'], 0), cfg['x1'] - cfg['x0'], 104,
                               facecolor=cfg['bg'], edgecolor='none', alpha=0.9, zorder=0))
        ax.text((cfg['x0'] + cfg['x1']) / 2, 101.5, cfg['title'], ha='center', va='top',
                fontsize=16, fontweight='bold', color=MORANDI['dark'])
        ax.text((cfg['x0'] + cfg['x1']) / 2, 95.5, cfg['subtitle'], ha='center', va='top',
                fontsize=13.5, color=MORANDI['dark'])

        xs = [cfg['x0'] + off for off in stage_offsets]
        ys = cfg['levels']
        ax.step(xs, ys, where='post', color=cfg['color'], lw=3.2, zorder=3)
        ax.plot(xs, ys, 'o', color=cfg['color'], markersize=6.5, markeredgecolor='white', markeredgewidth=1.2, zorder=4)

        for i, label in enumerate(stage_labels):
            ax.text(xs[i], 2.8, label, ha='center', va='bottom', fontsize=11.2, color=MORANDI['dark'])

        peak_x, peak_y = cfg['peak']
        ax.add_patch(FancyArrowPatch((peak_x - 0.65, peak_y - 10), (peak_x + 0.18, peak_y + 1.8),
                                     arrowstyle='->', mutation_scale=12, lw=1.4, color=cfg['color']))
        ax.text(peak_x - 0.85, min(peak_y + 9, 98), 'memory growth', fontsize=12.2,
                color=cfg['color'], rotation=23, fontweight='bold')
        ax.text(peak_x + 0.1, peak_y - 2.5, cfg['bottleneck'], fontsize=11.8, color=MORANDI['dark'],
                ha='left', va='top',
                bbox=dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.25', alpha=0.7))
        ax.text((cfg['x0'] + cfg['x1']) / 2, 12.5, cfg['complexity'], ha='center', va='center',
                fontsize=13.5, color=cfg['color'], fontweight='bold')
        ax.text((cfg['x0'] + cfg['x1']) / 2, 7.2, cfg['note'], ha='center', va='center',
                fontsize=11.5, color=MORANDI['dark'])

    draw_corn(ax, 1.0, 43, MORANDI['green'])
    ax.add_patch(Rectangle((1.75, 22), 0.95, 14, facecolor=MORANDI['grey'], edgecolor='white', lw=0.8, alpha=0.6))
    for gx in np.linspace(1.75, 2.7, 4):
        ax.plot([gx, gx], [22, 36], color='white', lw=0.7, alpha=0.9)
    for gy in np.linspace(22, 36, 5):
        ax.plot([1.75, 2.7], [gy, gy], color='white', lw=0.7, alpha=0.9)

    draw_tokens(ax, 4.85, 44, MORANDI['red'])
    draw_tokens(ax, 5.75, 44, MORANDI['red'])
    draw_attention(ax, 6.3, 60, MORANDI['red'])

    draw_corn(ax, 8.85, 36, MORANDI['green'])
    draw_tree(ax, 9.85, 30, MORANDI['blue'])
    draw_tree(ax, 10.65, 28, MORANDI['blue'])

    ax.text(0.1, 102.3, 'A', fontsize=20, fontweight='bold', color=MORANDI['dark'])
    ax.text(6.0, 0.9, 'Input preparation → bottleneck computation → model execution → prediction output',
            ha='center', va='bottom', fontsize=12.2, color=MORANDI['dark'],
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.6, pad=1.8))

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Fig1A_Complexity_Schematic.pdf"), dpi=300)
    plt.close()


# ================= 3. 图 1B: 显存爆炸墙 (Dimensionality Wall) =================
def plot_1b_memory_wall():
    print("[*] 绘制 Fig 1B: 显存爆炸墙 (Memory Complexity)...")

    def calc_mem(L, B, m_type):
        if m_type == 'Standard Transformer':
            return (7100 / (42129 ** 2)) * B * (L ** 2)
        elif m_type == 'GBLUP':
            return np.full_like(L, 134)
        elif m_type == 'LightGBM':
            return 10 + (L * B * 0.0005)

    L_seq = np.linspace(1000, 50000, 100)
    batch_sizes = [1, 4, 16]

    fig, axes = plt.subplots(3, 1, figsize=(8, 11.5), sharex=True, gridspec_kw={'hspace': 0.2})

    for i, B in enumerate(batch_sizes):
        ax = axes[i]
        l1, = ax.plot(L_seq, calc_mem(L_seq, B, 'Standard Transformer'), color=MORANDI['red'], linewidth=3)
        l2, = ax.plot(L_seq, calc_mem(L_seq, B, 'LightGBM'), color=MORANDI['blue'], linewidth=3, linestyle='-.')
        l3, = ax.plot(L_seq, calc_mem(L_seq, B, 'GBLUP'), color=MORANDI['grey'], linewidth=3, linestyle='--')

        ax.set_yscale('log')
        ax.set_ylim(10, 1000000)
        ax.tick_params(axis='both', which='major', labelsize=20)

        ax.axhline(24576, color='black', linestyle=':', linewidth=1.5, alpha=0.6)
        ax.axhline(81920, color='darkred', linestyle='-.', linewidth=1.5, alpha=0.6)

        if i == 0:
            ax.text(1500, 28000, "RTX 4090 (24GB)", color='black', fontsize=20, alpha=0.8)
            ax.text(1500, 95000, "A100 (80GB)", color='darkred', fontsize=20, alpha=0.8)
            fig.legend([l1, l2, l3],
                       [r'Transformer', r'LightGBM', r'GBLUP'],
                       loc='upper center', bbox_to_anchor=(0.5, 0.95), fontsize=20, ncol=3, frameon=False,
                       columnspacing=0.1)

            # 【修改点】: 42k 标签横向放置在顶部，防止和右下角重叠
            ax.text(42129, 300000, "42k SNPs", color=MORANDI['dark'], fontsize=20, ha='center', va='bottom')

        ax.axvline(42129, color=MORANDI['dark'], linestyle=':', alpha=0.5)
        ax.text(49000, 20, f"Batch = {B}", ha='right', va='top', fontsize=22, fontweight='bold',
                bbox=dict(facecolor='none', alpha=0.8, edgecolor='none'))
    axes[2].set_xlim(10, 50000)

    axes[2].set_xlabel("Sequence Length $L$", fontweight='bold', fontsize=24)

    fig.text(0.012, 0.5, "Estimated VRAM use (MB)", va='center',
             rotation='vertical', fontsize=24, fontweight='bold')
    plt.tight_layout(rect=[0.045, 0, 1, 0.92])
    plt.savefig(os.path.join(SAVE_DIR, "Fig1B_Memory_Wall.pdf"), dpi=500)
    plt.close()


# ================= 4. 图 1C: Patch 粒度寻优 (Ablation) =================
def plot_1c_patch_ablation():
    print("[*] 绘制 Fig 1C: Patch Size 粒度寻优...")
    csv_path = "10_Ablation_Results/ablation_patch_size.csv"

    if os.path.exists(csv_path):
        df_patch = pd.read_csv(csv_path)
    else:
        df_patch = pd.DataFrame({
            'Patch_Size': [50, 100, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000],
            'PCC': [0.7003, 0.7502, 0.7903, 0.8147, 0.8088, 0.8010, 0.8035, 0.8030, 0.7939, 0.8010, 0.7952, 0.8033]
        })

    df_patch = df_patch.sort_values('Patch_Size')

    fig, ax = plt.subplots(figsize=(9, 5.5))

    ax.plot(df_patch['Patch_Size'], df_patch['PCC'], color=MORANDI['blue'], lw=2.5, marker='o', markersize=8,
            markerfacecolor='white', markeredgewidth=2)

    # 【修改点】: 在每个散点正上方添加精确数值标签
    for _, row in df_patch.iterrows():
        ax.text(row['Patch_Size'], row['PCC'] + 0.0025, f"{row['PCC']:.2f}",
                ha='center', va='bottom', fontsize=22, color=MORANDI['dark'])

    selected_row = df_patch.loc[df_patch['Patch_Size'] == 600].iloc[0]
    ax.scatter(selected_row['Patch_Size'], selected_row['PCC'], color=MORANDI['red'], s=120, zorder=5)

    # 【修改点】: 最优点说明文字放置在正下方
    ax.annotate(f"Selected: P={int(selected_row['Patch_Size'])}\n(PCC=0.8089)",
                (selected_row['Patch_Size'], selected_row['PCC'] - 0.001),
                xytext=(35, -35), textcoords='offset points', ha='center', va='top',
                color=MORANDI['red'], fontweight='bold', fontsize=24,
                arrowprops=dict(arrowstyle="->", color=MORANDI['red'], lw=1.5))

    ax.set_xlabel("Genomic Patch Size ($P$)", fontweight='bold', fontsize=24)
    ax.set_ylabel("Predictive Accuracy (PCC)", fontweight='bold', fontsize=24)

    # 动态拓展 Y 轴上限，防止上方文字被截断
    ax.set_ylim(df_patch['PCC'].min() - 0.015, df_patch['PCC'].max() + 0.015)
    ax.tick_params(axis='both', which='major', labelsize=20)

    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Fig1C_Patch_Ablation.pdf"), dpi=500)
    plt.close()


def plot_1d_variance_collapse():
    print("[*] 绘制 Fig 1D: 方差坍缩密度对比图...")

    # ---- 加载真实表型 ----
    baseline_csv = "../01_Baselines_Results/predictions/Transformer_pred_true.csv"
    if os.path.exists(baseline_csv):
        df_base = pd.read_csv(baseline_csv)
        true_vals = df_base['y_true'].values
        pred_vals = df_base['y_pred'].values
        print(f"  已加载标准 Transformer 基线数据: {len(df_base)} 条记录")
    else:
        print(f"[!] 找不到 {baseline_csv}，使用模拟数据预览")
        np.random.seed(42)
        true_vals = np.random.normal(loc=250, scale=40, size=5000)
        pred_vals = np.random.normal(loc=250, scale=12, size=5000)

    # ---- 计算关键指标 ----
    pcc = np.corrcoef(true_vals, pred_vals)[0, 1]
    var_ratio = np.var(pred_vals) / np.var(true_vals)

    fig, ax = plt.subplots(figsize=(9, 4))

    # 真实表型分布
    sns.kdeplot(true_vals, color='grey', linewidth=2, linestyle='-',
                shade=True, alpha=0.25, label='Observed target', ax=ax)
    # 标准 Transformer 预测分布
    sns.kdeplot(pred_vals, color=MORANDI['blue'], linewidth=2.5, linestyle='--',
                label='Standard Transformer', ax=ax)

    # 动态 X 轴
    x_min, x_max = true_vals.min(), true_vals.max()
    margin = (x_max - x_min) * 0.15
    ax.set_xlim(x_min - margin, x_max + margin)

    mean_val = true_vals.mean()
    y_max = ax.get_ylim()[1]

    # 方差坍缩箭头标注
    ax.annotate("Variance\ncompression",
                xy=(mean_val, y_max * 0.5), xytext=(mean_val + 70, y_max * 0.8),
                ha='center', color=MORANDI['blue'], fontweight='bold', fontsize=22,
                arrowprops=dict(arrowstyle="->", color=MORANDI['blue'], lw=1.5))

    # ---- 左下角数值指标 ----
    metrics_text = f"PCC = {pcc:.4f}\nVarRatio = {var_ratio:.4f}"
    ax.text(0.02, 0.05, metrics_text,
            transform=ax.transAxes, fontsize=18,
            verticalalignment='bottom', horizontalalignment='left',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='lightgrey', alpha=0.9),
            family='serif')

    ax.set_xlabel("Target value", fontweight='bold', fontsize=22)
    ax.set_ylabel("Density", fontweight='bold', fontsize=22)
    ax.tick_params(axis='both', which='major', labelsize=20)

    fmt = ticker.ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.get_offset_text().set_fontsize(20)

    ax.legend(loc='upper left', frameon=False, fontsize=20)
    sns.despine()

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Fig1D_Variance_Collapse.pdf"), dpi=500)
    plt.close()




if __name__ == "__main__":
    plot_1a_complexity_schematic()
    plot_1b_memory_wall()
    plot_1c_patch_ablation()
    plot_1d_variance_collapse()
    print(f"\n[*] 完美微调！Figure 1 面板已重新生成至 {SAVE_DIR}/")
