import pandas as pd
import numpy as np
import os
import gzip

# ================= 配置区域 =================
PATCH_FILE = "key_patch_locations.csv"
GFF_FILE = "../00_Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3/B73_GOTerms-new_v5.gff3"
FUNC_FILE = "../00_Data/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1.gff3/Zm-B73-REFERENCE-NAM-5.0_Zm00001eb.1_entap_results.tsv"
OUTPUT_FILE = "final_candidate_genes_entap.csv"

KEYWORDS = [
    "yield", "ear", "grain", "seed", "starch", "sugar", "kinase",
    "transcription factor", "auxin", "gibberellin", "ethylene",
    "cytokinin", "photosynthesis", "growth", "development",
    "flowering", "meristem", "NAC", "MYB", "WRKY", "bZIP",
    "synthase", "transporter", "hormone", "responsive", "QTL"
]


def parse_gff_attributes(attr_str):
    attributes = {}
    for part in attr_str.strip().split(';'):
        if '=' in part:
            key, value = part.split('=', 1)
            attributes[key] = value
    return attributes


def run_annotation_v4():
    print(f"[*] Step 1: Loading Patch Locations...")
    df_patches = pd.read_csv(PATCH_FILE)

    print(f"[*] Step 2: Scanning GFF3 with Center-Distance Logic...")
    candidate_genes = []

    with open(GFF_FILE, 'r') as f:
        for line in f:
            if line.startswith('#'): continue
            parts = line.strip().split('\t')
            if len(parts) < 9: continue
            if parts[2] != 'gene': continue

            chrom = parts[0].replace('chr', '').replace('Chr', '')
            start = int(parts[3])
            end = int(parts[4])

            relevant_patches = df_patches[df_patches['Chromosome'].astype(str) == chrom]
            if relevant_patches.empty: continue

            best_patch = None
            min_dist = float('inf')

            for _, patch in relevant_patches.iterrows():
                p_start = patch['Start_BP'] - 50000
                p_end = patch['End_BP'] + 50000

                if (start <= p_end) and (end >= p_start):
                    gene_center = (start + end) / 2
                    patch_center = (patch['Start_BP'] + patch['End_BP']) / 2
                    dist = abs(gene_center - patch_center)

                    if dist < min_dist:
                        min_dist = dist
                        best_patch = patch

            if best_patch is not None:
                attrs = parse_gff_attributes(parts[8])
                g_id = attrs.get('ID')
                if g_id:
                    # [新增保险] 确保去除前缀，纯净匹配
                    g_id = g_id.replace('gene:', '').replace('transcript:', '')
                    candidate_genes.append({
                        'Patch_ID': best_patch['Patch_ID'],
                        'Label': best_patch['Label'],
                        'Gene_ID': g_id,
                        'Chr': chrom,
                        'Start': start,
                        'End': end
                    })

    print(f"    -> Found {len(candidate_genes)} uniquely assigned genes.")
    if len(candidate_genes) == 0: return

    print(f"[*] Step 3: Loading EnTAP Functional Annotations...")
    func_map = {}
    open_func = gzip.open if FUNC_FILE.endswith('.gz') else open
    mode = 'rt' if FUNC_FILE.endswith('.gz') else 'r'

    try:
        with open_func(FUNC_FILE, mode, encoding='utf-8', errors='ignore') as f:
            header_line = f.readline().strip()
            headers = header_line.split('\t')

            # ==== 核心修复：恢复为 -1，防止被循环错误覆盖 ====
            id_col_idx = -1
            desc_indices = []

            for i, h in enumerate(headers):
                h_lower = h.lower()
                if 'query' in h_lower or 'subject' in h_lower or 'transcript' in h_lower or 'gene' in h_lower:
                    if id_col_idx == -1:
                        id_col_idx = i
                if 'desc' in h_lower or 'function' in h_lower or 'pathway' in h_lower or 'alias' in h_lower:
                    desc_indices.append(i)

            if id_col_idx == -1:
                print("[Warning] Could not auto-detect ID column. Assuming column 0.")
                id_col_idx = 0
            # ===================================================

            for line in f:
                parts = line.strip().split('\t')
                if len(parts) <= id_col_idx: continue
                raw_id = parts[id_col_idx]
                gene_id = raw_id.split('_')[0]

                descs = [parts[idx] for idx in desc_indices if idx < len(parts) and parts[idx] and parts[idx] != '.']
                full_desc = " | ".join(descs)

                if gene_id not in func_map:
                    func_map[gene_id] = full_desc
                else:
                    if len(func_map[gene_id]) < 1000:
                        func_map[gene_id] += " | " + full_desc
    except Exception as e:
        print(f"[Error] Failed to read annotation file: {e}")
        return

    print(f"    -> Loaded annotations for {len(func_map)} unique genes.")

    print(f"[*] Step 4: Merging and Filtering...")
    final_results = []
    for item in candidate_genes:
        g_id = item['Gene_ID']
        desc = func_map.get(g_id, "No functional description found")
        highlight = next((f"★ {kw.upper()}" for kw in KEYWORDS if kw.lower() in desc.lower()), "")

        final_results.append({
            'Patch_ID': item['Patch_ID'],
            'Patch_Label': item['Label'],
            'Gene_ID': g_id,
            'Location': f"Chr{item['Chr']}:{item['Start']}-{item['End']}",
            'Highlight': highlight,
            'Description': desc
        })

    df_final = pd.DataFrame(final_results)
    # 按 Highlight (带星号的排前面) 和 Patch_ID 排序
    df_final = df_final.sort_values(by=['Highlight', 'Patch_ID'], ascending=[False, True])
    df_final.to_csv(OUTPUT_FILE, index=False)
    print(f"[*] DONE! Clean database saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    run_annotation_v4()