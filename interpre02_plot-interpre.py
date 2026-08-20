import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker
from matplotlib.patches import FancyArrowPatch
import os
import matplotlib.font_manager as fm


# ================= 1. 字体与环境鲁棒性配置 =================
def setup_fonts():
    # 尝试寻找系统中的 Times New Roman
    font_names = [f.name for f in fm.fontManager.ttflist]
    target_font = 'Times New Roman'
    if target_font not in font_names:
        # 如果找不到，尝试 STIX 或 DejaVu Serif (SCI 备选)
        if 'STIXGeneral' in font_names:
            target_font = 'STIXGeneral'
        elif 'DejaVu Serif' in font_names:
            target_font = 'DejaVu Serif'
        else:
            target_font = 'serif'
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = [target_font]
    plt.rcParams['mathtext.fontset'] = 'stix'
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['pdf.fonttype'] = 42
# ======= 新增以下三行，全局放大刻度和图例字体 =======
    plt.rcParams['xtick.labelsize'] = 18
    plt.rcParams['ytick.labelsize'] = 18
    plt.rcParams['legend.fontsize'] = 18

setup_fonts()

MORANDI = {
    'blue': '#778AAD', 'cream': '#F8F4EC', 'coffee': '#EAE0D5',
    'green': '#8E9775', 'red': '#D9827C', 'orange': '#D4A373', 'dark': '#4F4A45'
}

DATA_DIR = "GPAT_v6_Interpretability"
SAVE_DIR = "Figure_4_Final_Refined"
os.makedirs(SAVE_DIR, exist_ok=True)


def set_sci_axis(ax, axis='both'):
    """强制使用科学计数法，并放大角标"""
    fmt = ticker.ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((0, 0))
    if axis in ['y', 'both']:
        ax.yaxis.set_major_formatter(fmt)
        # 放大Y轴科学计数法角标 (需要强制更新一下绘制才能获取到 text)
        ax.figure.canvas.draw_idle()
        ax.yaxis.get_offset_text().set_fontsize(18)

    if axis in ['x', 'both']:
        ax.xaxis.set_major_formatter(fmt)
        # 放大X轴科学计数法角标
        ax.figure.canvas.draw_idle()
        ax.xaxis.get_offset_text().set_fontsize(18)


# ================= 2. 图 4A: 无缝宽屏曼哈顿图 =================
def plot_manhattan_refined():
    print("[*] 绘制图 4A: 宽屏无缝曼哈顿图...")
    df_snp = pd.read_csv(os.path.join(DATA_DIR, "ensemble_snp_saliency.csv"))
    df_snp = df_snp.sort_values(['Chromosome', 'Position'])

    chr_lengths = df_snp.groupby('Chromosome')['Position'].max()
    chr_offsets = [0]
    for i in range(1, len(chr_lengths)):
        chr_offsets.append(chr_offsets[-1] + chr_lengths.iloc[i - 1])
    df_snp['Absolute_Pos'] = df_snp['Position'] + df_snp['Chromosome'].map(dict(zip(chr_lengths.index, chr_offsets)))

    fig, ax = plt.subplots(figsize=(16, 3.2))  # 进一步矮化

    patches = df_snp['Patch_ID'].unique()
    edges = [0]
    for pid in patches:
        edges.append(df_snp[df_snp['Patch_ID'] == pid]['Absolute_Pos'].max())

    for i in range(len(edges) - 1):
        bg_color = MORANDI['cream'] if i % 2 == 0 else MORANDI['coffee']
        ax.axvspan(edges[i], edges[i + 1], facecolor=bg_color, alpha=0.7, zorder=0, edgecolor='none')

    colors = [MORANDI['blue'], MORANDI['green']] * 5
    x_ticks = []
    for i, (chrom, group) in enumerate(df_snp.groupby('Chromosome')):
        ax.scatter(group['Absolute_Pos'], group['Saliency'], c=colors[i], s=7, alpha=0.8, zorder=2)
        x_ticks.append(group['Absolute_Pos'].mean())

    top_snps = df_snp.nlargest(15, 'Saliency')
    for _, row in top_snps.iterrows():
        ax.annotate(f"P{int(row['Patch_ID'])}", (row['Absolute_Pos'], row['Saliency']),
                    xytext=(0, 6), textcoords='offset points', ha='center',
                    fontsize=12, color=MORANDI['red'], fontweight='bold',
                    arrowprops=dict(arrowstyle='-', color=MORANDI['red'], lw=0.5))

    ax.set_xlim(0, df_snp['Absolute_Pos'].max())
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"Chr{i + 1}" for i in range(10)], fontsize=20, fontweight='bold')
    set_sci_axis(ax, 'y')
    ax.set_ylabel('Saliency ($S_i$)', fontsize=20, fontweight='bold')
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Fig4A_Manhattan_Final.svg"))
    plt.close()


# ================= 3. 图 4B: 对角线桥接互作图 (刻度 40) =================
def plot_attention_refined():
    print("[*] 绘制图 4B: 对角线桥接互作热力图...")
    attn_map = np.load(os.path.join(DATA_DIR, "ensemble_attention_map.npy"))
    np.fill_diagonal(attn_map, 0)

    plt.figure(figsize=(9, 8.5))
    mask = np.triu(np.ones_like(attn_map, dtype=bool))

    # 调整刻度间隔为 40
    ax = sns.heatmap(attn_map, mask=mask, cmap="YlGnBu", cbar=True, square=True,
                     xticklabels=4, yticklabels=4,
                     cbar_kws={'shrink': 0.6})
    cbar = ax.collections[0].colorbar
    # 修改刻度数字的大小 (例如 16)
    cbar.ax.tick_params(labelsize=18)

    # 修改侧边标题的大小和粗细 (例如 18)
    cbar.set_label('Epistatic Attention Weight', fontsize=20, fontweight='bold')
    n = attn_map.shape[0]
    threshold = np.percentile(attn_map, 99.5)

    for i in range(n):
        for j in range(i + 1, n):
            weight = attn_map[i, j]
            if weight > threshold:
                lw = (weight / attn_map.max()) * 3.0
                arrow = FancyArrowPatch(
                    posA=(i + 0.5, i + 0.5), posB=(j + 0.5, j + 0.5),
                    connectionstyle="arc3,rad=-0.4",
                    color=MORANDI['red'], lw=lw, alpha=0.5, arrowstyle="-"
                )
                ax.add_patch(arrow)

    ax.set_xlabel("Genomic Patch Index (Interval=40)", fontsize=20, fontweight='bold')
    ax.set_ylabel("Genomic Patch Index (Interval=40)", fontsize=20, fontweight='bold')
    set_sci_axis(ax.figure.axes[-1], 'y')  # 图例也用科学计数法
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Fig4B_Attention_Final.svg"))
    plt.close()


# ================= 4. 图 4C: 增强标注四象限图 (图例右上) =================
def plot_quadrant_refined():
    print("[*] 绘制图 4C: 核心分类四象限图...")
    df_patch = pd.read_csv(os.path.join(DATA_DIR, "ensemble_patch_metrics.csv"))

    x, y = df_patch['Saliency_Max'], df_patch['Hub_Score']
    x_thresh, y_thresh = x.mean() + 0.5 * x.std(), y.mean() + 0.5 * y.std()

    plt.figure(figsize=(9, 8))

    drivers = df_patch[(df_patch['Saliency_Max'] >= x_thresh) & (df_patch['Hub_Score'] >= y_thresh)]
    regulators = df_patch[(df_patch['Saliency_Max'] < x_thresh) & (df_patch['Hub_Score'] >= y_thresh)]
    effectors = df_patch[(df_patch['Saliency_Max'] >= x_thresh) & (df_patch['Hub_Score'] < y_thresh)]
    bg = df_patch[(df_patch['Saliency_Max'] < x_thresh) & (df_patch['Hub_Score'] < y_thresh)]

    plt.scatter(bg['Saliency_Max'], bg['Hub_Score'], c=MORANDI['blue'], alpha=0.2, s=35, label='Background')
    plt.scatter(drivers['Saliency_Max'], drivers['Hub_Score'], c=MORANDI['red'], s=65, edgecolors='white',
                label='Key Drivers')
    plt.scatter(regulators['Saliency_Max'], regulators['Hub_Score'], c=MORANDI['orange'], s=65, edgecolors='white',
                label='Hidden Regulators')
    plt.scatter(effectors['Saliency_Max'], effectors['Hub_Score'], c=MORANDI['green'], s=65, edgecolors='white',
                label='Specific Effectors')

    # 每个区域各标 8 个
    def label_top(df_sub, col, k=8, color=MORANDI['dark']):
        for _, r in df_sub.nlargest(k, col).iterrows():
            plt.annotate(f"P{int(r['Patch_ID'])}", (r['Saliency_Max'], r['Hub_Score']),
                         xytext=(3, 3), textcoords='offset points', fontsize=20, fontweight='bold', color=color)

    label_top(drivers, 'Hub_Score', color=MORANDI['red'])
    label_top(regulators, 'Hub_Score', color=MORANDI['orange'])
    label_top(effectors, 'Saliency_Max', color=MORANDI['green'])

    plt.axvline(x_thresh, color=MORANDI['dark'], ls='--', lw=1, alpha=0.4)
    plt.axhline(y_thresh, color=MORANDI['dark'], ls='--', lw=1, alpha=0.4)

    set_sci_axis(plt.gca(), 'both')
    plt.xlabel("Local Additive Effect ($S_i$)", fontsize=20, fontweight='bold')
    plt.ylabel("Global Epistatic Regulation ($H_i$)", fontsize=20, fontweight='bold')

    # 图例位置修正为右上
    plt.legend(loc='lower left', frameon=True, fontsize=19, edgecolor=MORANDI['dark'])
    sns.despine()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, "Fig4C_Quadrant_Final.svg"))
    plt.close()


if __name__ == "__main__":
    plot_manhattan_refined()
    plot_attention_refined()
    plot_quadrant_refined()
    print(f"\n[*] 任务完成！高清 PDF 已保存至: {SAVE_DIR}/")
