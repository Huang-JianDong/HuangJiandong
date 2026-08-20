import pandas as pd
import numpy as np
import os
import gzip

# ================= 配置 =================
# 三大金刚：P195 (Driver), P191 (Effector), P78 (Regulator)
TARGET_PATCHES = [195, 191, 78]

# 路径
SNP_FILE = "GPAT_v6_Interpretability/ensemble_snp_saliency.csv"
GFF_FILE = "../Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3/B73_GOTerms-new_v5.gff3"
ANNOTATION_CSV = "../Data/final_candidate_genes_entap.csv"
ENTAP_RAW = "../Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1_entap_results.tsv.gz"  # 备用大表

# 窗口大小
WINDOW = 50000


# =======================================

def parse_gff_attributes(attr_str):
    attributes = {}
    for part in attr_str.strip().split(';'):
        if '=' in part:
            key, value = part.split('=', 1)
            attributes[key] = value
    return attributes


def get_closest_gene(chrom, peak_pos):
    """在 GFF 中寻找离 Peak 最近的基因"""
    min_dist = float('inf')
    closest_gene = None

    # 扩大搜索范围以防万一
    search_start = peak_pos - WINDOW
    search_end = peak_pos + WINDOW

    with open(GFF_FILE, 'r') as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split('\t')
            if len(parts) < 9: continue
            if parts[2] != 'gene': continue

            raw_chrom = parts[0].replace('chr', '').replace('Chr', '')
            if not raw_chrom.isdigit(): continue
            if int(raw_chrom) != int(chrom): continue

            start = int(parts[3])
            end = int(parts[4])

            # 计算距离 (如果在基因内部距离为0)
            if start <= peak_pos <= end:
                dist = 0
            else:
                dist = min(abs(start - peak_pos), abs(end - peak_pos))

            if dist < min_dist:
                min_dist = dist
                attrs = parse_gff_attributes(parts[8])
                closest_gene = attrs.get('ID')

    return closest_gene, min_dist


def lookup_function(gene_id):
    """查找基因功能描述"""
    desc = "No description found"

    # 1. 查 CSV
    if os.path.exists(ANNOTATION_CSV):
        try:
            df = pd.read_csv(ANNOTATION_CSV)
            hit = df[df['Gene_ID'].astype(str).str.contains(gene_id)]
            if not hit.empty:
                return hit.iloc[0]['Description']
        except:
            pass

    # 2. 查原始 EnTAP (如果 CSV 没找到)
    if desc == "No description found" and os.path.exists(ENTAP_RAW):
        try:
            with gzip.open(ENTAP_RAW, 'rt', errors='ignore') as f:
                for line in f:
                    if gene_id in line:
                        parts = line.strip().split('\t')
                        # 尝试取最后几列作为描述
                        if len(parts) > 5:
                            return parts[-1]
                        else:
                            return line.strip()
        except:
            pass

    return desc


def analyze_patches():
    print("[*] Loading SNP Data...")
    if not os.path.exists(SNP_FILE):
        print(f"[!] Error: {SNP_FILE} not found.");
        return

    df = pd.read_csv(SNP_FILE)

    results = []

    print(f"\n[*] Analyzing Targets: {TARGET_PATCHES}\n")

    for pid in TARGET_PATCHES:
        print(f"--- Analyzing Patch {pid} ---")

        # 1. 找 Peak SNP
        patch_data = df[df['Patch_ID'] == pid]
        if patch_data.empty:
            print(f"    Patch {pid} is empty/not found.")
            continue

        peak_snp = patch_data.loc[patch_data['Importance'].idxmax()]
        chrom = int(peak_snp['Chromosome'])
        pos = int(peak_snp['Position'])
        score = peak_snp['Importance']

        print(f"    Peak SNP: Chr{chrom} @ {pos} bp (Score: {score:.5f})")

        # 2. 找最近基因
        gene_id, dist = get_closest_gene(chrom, pos)

        if gene_id:
            print(f"    Closest Gene: {gene_id} (Distance: {dist} bp)")

            # 3. 查功能
            func = lookup_function(gene_id)
            # 简化描述，只取第一段
            short_func = func.split('|')[0][:100] + "..." if len(func) > 100 else func.split('|')[0]
            print(f"    Function: {short_func}")

            role = ""
            if pid == 195:
                role = "Key Driver (Top Right)"
            elif pid == 191:
                role = "Specific Effector (Bottom Right)"
            elif pid == 78:
                role = "Hidden Regulator (Top Left)"

            results.append({
                'Patch': pid, 'Role': role, 'Gene': gene_id,
                'Chr': chrom, 'Function': short_func
            })
        else:
            print("    No gene found nearby.")
        print("")

    # 打印总结表
    print("\n" + "=" * 80)
    print(f"{'Patch':<6} | {'Role':<30} | {'Gene':<15} | {'Function'}")
    print("-" * 80)
    for r in results:
        print(f"{r['Patch']:<6} | {r['Role']:<30} | {r['Gene']:<15} | {r['Function']}")
    print("=" * 80)


if __name__ == "__main__":
    analyze_patches()