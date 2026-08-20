import pandas as pd
import os

# 读取我们之前生成的 Patch 指标表
df_metrics = pd.read_csv("GPAT_v6_Interpretability/ensemble_patch_metrics.csv")

# 定义阈值 (均值 + 0.5个标准差)
x_thresh = df_metrics['Saliency_Max'].mean() + 0.5 * df_metrics['Saliency_Max'].std()
y_thresh = df_metrics['Hub_Score'].mean() + 0.5 * df_metrics['Hub_Score'].std()

# 筛选三大类目标 Patch
drivers = df_metrics[(df_metrics['Saliency_Max'] >= x_thresh) & (df_metrics['Hub_Score'] >= y_thresh)]
regulators = df_metrics[(df_metrics['Saliency_Max'] < x_thresh) & (df_metrics['Hub_Score'] >= y_thresh)]
effectors = df_metrics[(df_metrics['Saliency_Max'] >= x_thresh) & (df_metrics['Hub_Score'] < y_thresh)]

# 取出 Top 候选者 (比如每类取 Top 20，为了让补充表格更丰满)
top_drivers = drivers.nlargest(20, 'Hub_Score').copy()
top_drivers['Label'] = 'Key Driver'

top_regulators = regulators.nlargest(20, 'Hub_Score').copy()
top_regulators['Label'] = 'Hidden Regulator'

top_effectors = effectors.nlargest(20, 'Saliency_Max').copy()
top_effectors['Label'] = 'Specific Effector'

# 合并
targets = pd.concat([top_drivers, top_regulators, top_effectors])

# 整理为 gene_annotation.py 需要的格式
output = pd.DataFrame({
    'Patch_ID': targets['Patch_ID'],
    'Chromosome': targets['Chr'],
    'Start_BP': targets['Pos_Start'],
    'End_BP': targets['Pos_End'],
    'Label': targets['Label']
})

output.to_csv("key_patch_locations.csv", index=False)
print(f"[*] 成功生成靶点清单 key_patch_locations.csv，共包含 {len(output)} 个核心基因组区间。")