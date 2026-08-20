import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import numpy as np
import os

# ================= 1. 配置 =================
GFF_FILE = "../00_Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3/B73_GOTerms-new_v5.gff3"
SAVE_DIR = "Figure_4_Final_Refined"
os.makedirs(SAVE_DIR, exist_ok=True)

# 统一顶刊字体
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'STIXGeneral', 'DejaVu Serif']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12

# 目标基因与对应 Peak SNP 信息 (来自你刚才跑出的数据)
TARGETS = [
    {
        'patch': 'P0', 'chrom': 1, 'snp_pos': 1625574, 'gene_id': 'Zm00001eb000370',
        'name': 'DPBB_1', 'role': 'Hidden Regulator', 'color': '#D4A373'  # 脏橘色
    },
    {
        'patch': 'P43', 'chrom': 6, 'snp_pos': 165736302, 'gene_id': 'Zm00001eb290800',
        'name': 'LRR-RLK', 'role': 'Key Driver', 'color': '#D9827C'  # 灰粉色
    },
    {
        'patch': 'P62', 'chrom': 9, 'snp_pos': 53361669, 'gene_id': 'Zm00001eb382340',
        'name': 'HATPase', 'role': 'Key Driver', 'color': '#778AAD'  # 灰蓝色
    }
]


# ================= 2. GFF3 解析器 =================
def extract_gene_structure(gene_id):
    """从 GFF3 中提取基因的全长和所有外显子区间"""
    gene_span = None
    exons = []

    try:
        with open(GFF_FILE, 'r') as f:
            for line in f:
                if line.startswith('#'): continue
                if gene_id not in line: continue

                parts = line.strip().split('\t')
                if len(parts) < 9: continue

                feat_type = parts[2]
                start, end = int(parts[3]), int(parts[4])

                if feat_type == 'gene' and gene_id in parts[8]:
                    gene_span = (start, end)
                elif feat_type == 'exon':
                    # 避免混入其他转录本，通常只取第一个转录本 T001
                    if f"{gene_id}_T001" in parts[8] or f"{gene_id}_P001" in parts[8]:
                        exons.append((start, end))

            # 如果没找到 T001 的外显子，退而求其次抓取所有属于该基因的 exon
            if not exons:
                f.seek(0)
                for line in f:
                    if line.startswith('#'): continue
                    if gene_id in line and parts[2] == 'exon':
                        start, end = int(parts[3]), int(parts[4])
                        exons.append((start, end))

    except Exception as e:
        print(f"读取 GFF3 出错: {e}")

    return gene_span, exons


# ================= 3. 绘图逻辑 =================
def plot_gene_tracks():
    print("[*] 正在绘制基因结构轨道图 (Gene Tracks)...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))

    for i, target in enumerate(TARGETS):
        ax = axes[i]
        gene_span, exons = extract_gene_structure(target['gene_id'])

        if not gene_span:
            print(f"[!] 未能在 GFF 中精确定位 {target['gene_id']} 的结构。")
            continue

        g_start, g_end = gene_span
        snp_pos = target['snp_pos']

        # 确定绘图的 X 轴范围 (囊括 SNP 和 基因)
        plot_min = min(g_start, snp_pos) - 5000
        plot_max = max(g_end, snp_pos) + 5000

        # 1. 画一条代表染色体的底线 (Intron / UTR 连线)
        ax.plot([g_start, g_end], [0, 0], color=target['color'], lw=1.5, zorder=1)

        # 2. 画外显子 (Exon Blocks)
        for ex_start, ex_end in exons:
            rect = patches.Rectangle((ex_start, -0.15), ex_end - ex_start, 0.3,
                                     linewidth=0, facecolor=target['color'], zorder=2)
            ax.add_patch(rect)

        # 3. 画 Peak SNP 的垂直虚线
        ax.axvline(x=snp_pos, color='#4F4A45', linestyle='--', linewidth=1.2, zorder=0)

        # 4. 标注距离双箭头
        dist = abs((g_start + g_end) / 2 - snp_pos) if not (g_start <= snp_pos <= g_end) else 0
        if dist > 0:
            # 箭头两端
            anchor_gene = g_start if snp_pos < g_start else g_end
            ax.annotate('', xy=(snp_pos, 0.6), xytext=(anchor_gene, 0.6),
                        arrowprops=dict(arrowstyle='<->', color='#4F4A45', lw=0.8))
            # 距离文字
            ax.text((snp_pos + anchor_gene) / 2, 0.65, f"{dist / 1000:.1f}kb",
                    ha='center', va='bottom', fontsize=12, family='Times New Roman')

        # 5. 标注基因名称与ID
        ax.text((g_start + g_end) / 2, 0.25, f"{target['name']}\n({target['gene_id']})",
                color=target['color'], ha='center', va='bottom',
                fontsize=13, fontweight='bold', family='Times New Roman')

        # 美化坐标轴
        ax.set_xlim(plot_min, plot_max)
        ax.set_ylim(-0.8, 1.0)
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#4F4A45')

        # X 轴转为 Mb
        ticks = np.linspace(plot_min, plot_max, 4)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{x / 1000000:.2f}M" for x in ticks], fontsize=12)
        ax.set_xlabel(f"Chr {target['chrom']} Position", fontsize=14, fontweight='bold')

        # 左上角字母编号 a, b, c (对应 d, e, f)
        ax.text(0.02, 0.95, chr(100 + i), transform=ax.transAxes,
                fontsize=20, fontweight='bold', va='top')

    plt.tight_layout()
    plt.rcParams['svg.fonttype'] = 'none'
    plt.savefig(os.path.join(SAVE_DIR, "Fig4_Gene_Tracks.svg"))
    print(f"[*] 基因结构轨道图已保存至 {SAVE_DIR}/Fig4_Gene_Tracks.pdf")


if __name__ == "__main__":
    plot_gene_tracks()
