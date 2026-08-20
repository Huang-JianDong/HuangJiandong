import pandas as pd
import numpy as np
import os
import gzip

# ================= 配置 =================
TARGET_PATCHES = [0, 48, 62]

SNP_FILE = "GPAT_v6_Interpretability/ensemble_snp_saliency.csv"
GFF_FILE = "../00_Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3/B73_GOTerms-new_v5.gff3"
ANNOTATION_CSV = "key_patch_locations.csv"

# 【核心修复】：同时兼容解压和未解压的 EnTAP 大表
ENTAP_RAW_TSV = "../00_Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1_entap_results.tsv"
ENTAP_RAW_GZ = "../00_Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1_entap_results.tsv.gz"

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
    min_dist = float('inf')
    closest_gene = None
    try:
        with open(GFF_FILE, 'r') as f:
            for line in f:
                if line.startswith('#'): continue
                parts = line.strip().split('\t')
                if len(parts) < 9 or parts[2] != 'gene': continue

                raw_chrom = parts[0].replace('chr', '').replace('Chr', '')
                if not raw_chrom.isdigit() or int(raw_chrom) != int(chrom): continue

                start, end = int(parts[3]), int(parts[4])
                dist = 0 if start <= peak_pos <= end else min(abs(start - peak_pos), abs(end - peak_pos))

                if dist < min_dist:
                    min_dist = dist
                    attrs = parse_gff_attributes(parts[8])
                    closest_gene = attrs.get('ID', '').replace('gene:', '').replace('transcript:', '')
    except Exception as e:
        print(f"  [Error] 读取 GFF 失败: {e}")
    return closest_gene, min_dist


def lookup_function(gene_id):
    """强制穿透查找基因功能描述"""
    # 1. 优先查高亮过滤后的 CSV
    if os.path.exists(ANNOTATION_CSV):
        try:
            df = pd.read_csv(ANNOTATION_CSV)
            hit = df[df['Gene_ID'].astype(str).str.contains(gene_id)]
            if not hit.empty:
                return hit.iloc[0]['Description']
        except:
            pass

    # 2. 查无过滤的原始 EnTAP 大表
    entap_file = None
    open_func = None

    if os.path.exists(ENTAP_RAW_TSV):
        entap_file = ENTAP_RAW_TSV
        open_func = lambda f: open(f, 'r', encoding='utf-8', errors='ignore')
    elif os.path.exists(ENTAP_RAW_GZ):
        entap_file = ENTAP_RAW_GZ
        open_func = lambda f: gzip.open(f, 'rt', errors='ignore')

    if entap_file:
        try:
            with open_func(entap_file) as f:
                for line in f:
                    if gene_id in line:
                        parts = line.strip().split('\t')
                        # 倒序查找非空的列作为描述
                        for p in reversed(parts):
                            if p and p != '.' and len(p) > 3:
                                return p
        except Exception as e:
            return f"[Error] 读取 EnTAP 时出错: {e}"
    else:
        return "[Warning] 找不到原始 EnTAP 数据库文件 (.tsv 或 .tsv.gz)，无法穿透查询！"

    return "Uncharacterized / Hypothetical protein (数据库中无描述)"


def analyze_patches():
    print("[*] Loading SNP Data...")
    df = pd.read_csv(SNP_FILE)
    results = []

    print(f"\n[*] Analyzing Targets: {TARGET_PATCHES}\n")

    for pid in TARGET_PATCHES:
        print(f"--- Analyzing Patch {pid} ---")
        patch_data = df[df['Patch_ID'] == pid]
        if patch_data.empty: continue

        peak_snp = patch_data.loc[patch_data['Saliency'].idxmax()]
        chrom, pos, score = int(peak_snp['Chromosome']), int(peak_snp['Position']), peak_snp['Saliency']
        print(f"    Peak SNP: Chr{chrom} @ {pos} bp (Score: {score:.5e})")

        gene_id, dist = get_closest_gene(chrom, pos)
        if gene_id:
            print(f"    Closest Gene: {gene_id} (Distance: {dist} bp)")
            func = lookup_function(gene_id)
            short_func = func.split('|')[0][:120] + "..." if len(func) > 120 else func.split('|')[0]
            print(f"    Function: {short_func}")
            results.append({'Patch': pid, 'Gene': gene_id, 'Chr': chrom, 'Function': short_func})
        else:
            print("    No gene found nearby.")
        print("")


if __name__ == "__main__":
    analyze_patches()