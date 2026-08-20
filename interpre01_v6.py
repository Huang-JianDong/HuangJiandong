import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import os
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings

warnings.filterwarnings('ignore')

# ================= 1. 全局配置 =================
X_FILE = "../00_Data/X_train_unbiased_42k.npy"
Y_FILE = "../00_Data/y_train_EW.npy"
SPLIT_FILE = "../00_Data/cv_splits.npy"
META_FILE = "../00_Data/snp_metadata_unbiased.csv"  # 你的 42k SNP 物理位置文件

WEIGHTS_DIR = "GPAT_v6_Final_Results/weights"
SAVE_DIR = "GPAT_v6_Interpretability"
os.makedirs(SAVE_DIR, exist_ok=True)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

CONFIG = {
    'd_model': 128,
    'n_heads': 4,
    'patch_size': 600,
    'dropout': 0.0,  # 解释模式必须关闭 Dropout
    'n_samples_for_saliency': 500,  # 使用 500 个样本来计算平均梯度和注意力
    'n_seeds': 5  # 集成 Fold 1 的 5 个 Seed 权重
}


# ================= 2. G-PAT v6 模型定义 =================
class GatedPatchEmbedding(nn.Module):
    def __init__(self, patch_size, d_model, dropout=0.0):
        super().__init__()
        self.fc = nn.Linear(patch_size, d_model * 2)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, C, L = x.shape
        P = self.fc.in_features
        N = L // P
        x = x[:, :, :N * P].reshape(B, N, P)
        val, gate = self.fc(x).chunk(2, dim=-1)
        return self.dropout(self.norm(val * torch.sigmoid(gate)))


class GPAT_v6_DualTrack(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = GatedPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.additive_base = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(config['d_model'], 1)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['d_model'], nhead=config['n_heads'],
            dim_feedforward=config['d_model'] * 2, dropout=config['dropout'], batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.alpha_gate = nn.Parameter(torch.full((1,), -2.0))
        self.interaction_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(config['d_model'], 1)
        )

    def forward(self, x):
        if x.dim() == 2: x = x.unsqueeze(1)
        x_emb = self.embed(x)
        base_score = self.additive_base(x_emb.permute(0, 2, 1))
        x_trans = self.transformer(x_emb)
        inter_score = self.interaction_head(x_trans.permute(0, 2, 1))
        gate = torch.sigmoid(self.alpha_gate)
        return base_score + gate * inter_score


# ================= 3. 核心提取逻辑 =================
def extract_features():
    print("[*] Loading Data and Metadata...")
    X_full = np.load(X_FILE, mmap_mode='r')
    splits = np.load(SPLIT_FILE, allow_pickle=True)

    # 获取特征维度和有效 Patch 数量
    n_markers = X_full.shape[1]
    P = CONFIG['patch_size']
    n_patches = n_markers // P

    # 加载元数据 (生成/映射 SNP 物理坐标)
    if os.path.exists(META_FILE):
        df_meta = pd.read_csv(META_FILE).iloc[:n_patches * P]
    else:
        print("  [Warning] Metadata not found. Generating dummy coordinates...")
        df_meta = pd.DataFrame({
            'SNP_ID': [f'SNP_{i}' for i in range(n_patches * P)],
            'Chromosome': (np.arange(n_patches * P) // 4000 % 10) + 1,
            'Position': (np.arange(n_patches * P) % 4000) * 1000
        })
    df_meta['Patch_ID'] = np.arange(len(df_meta)) // P

    # 提取 Fold 1 的独立测试集作为解释样本
    test_idx = splits[0]['val']
    np.random.seed(42)
    sample_idx = np.random.choice(test_idx, size=min(CONFIG['n_samples_for_saliency'], len(test_idx)), replace=False)

    imputer = SimpleImputer(strategy='mean')
    scaler_x = StandardScaler()
    # 防泄露规范：在训练集上 fit，在测试集提取子集上 transform
    imputer.fit(X_full[splits[0]['train']])
    scaler_x.fit(imputer.transform(X_full[splits[0]['train']]))
    X_samples = scaler_x.transform(imputer.transform(X_full[sample_idx]))

    t_X = torch.tensor(X_samples).float().to(DEVICE)

    ensemble_saliency = np.zeros(n_patches * P)
    ensemble_attention = np.zeros((n_patches, n_patches))

    # ================= 4. 挂载钩子与提取集成权重 =================
    print(f"\n[*] Extracing Interpretable Features (Ensemble over {CONFIG['n_seeds']} seeds)...")

    for seed in range(CONFIG['n_seeds']):
        weight_path = os.path.join(WEIGHTS_DIR, f"GPATv6_Fold1_Seed{seed}.pth")
        if not os.path.exists(weight_path):
            print(f"  [Error] Weight missing: {weight_path}")
            continue

        model = GPAT_v6_DualTrack(CONFIG).to(DEVICE)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
        model.eval()

        # 挂载前向钩子：提取最后一层 Transformer 的注意力矩阵
        # ================== 【核心修复：强迫输出 Attention 权重】 ==================
        # 1. 备份原始的前向传播函数
        original_forward = model.transformer.layers[-1].self_attn.forward

        # 2. 包装一个新函数，强行塞入 need_weights=True
        def forward_with_weights(*args, **kwargs):
            kwargs['need_weights'] = True
            kwargs['average_attn_weights'] = True  # 确保多头注意力平均
            return original_forward(*args, **kwargs)

        # 3. 替换掉原来的函数 (Monkey Patch)
        model.transformer.layers[-1].self_attn.forward = forward_with_weights

        # 4. 重新挂载前向钩子
        attn_maps = []

        def get_attention(module, inp, out):
            # 此时 out[1] 必定包含真实的注意力张量，不再是 None
            attn_maps.append(out[1].detach().cpu().numpy())

        hook_handle = model.transformer.layers[-1].self_attn.register_forward_hook(get_attention)
        # =========================================================================

        # 计算梯度 Saliency
        t_X.requires_grad = True
        preds = model(t_X)

        # 反向传播 (对全量预测值求和求导，提取边际效应梯度)
        preds.sum().backward()

        # 提取输入层的梯度绝对值，并在批次维度上求平均
        seed_saliency = t_X.grad.abs().mean(dim=0).squeeze().cpu().numpy()
        ensemble_saliency += seed_saliency[:n_patches * P]

        # 提取注意力矩阵，并在批次维度上求平均
        seed_attn = np.mean(attn_maps[0], axis=0)
        ensemble_attention += seed_attn

        hook_handle.remove()
        t_X.grad.zero_()
        print(f"  -> Seed {seed} extracted.")

    # 计算均值
    ensemble_saliency /= CONFIG['n_seeds']
    ensemble_attention /= CONFIG['n_seeds']

    # 计算全局 Hub 得分 (入度中心性：按列求和，即该 Patch 被其他多少个 Patch 关注)
    # 也可以按行求和（出度），通常上位性中被高频查询的 Hub 是关键
    hub_scores = ensemble_attention.sum(axis=0)

    # ================= 5. 数据规整与落盘 =================
    print("\n[*] Saving Biological Insight Data...")

    # 1. 细粒度：全 SNP 的 Saliency (用于画 Manhattan 图)
    df_meta['Saliency'] = ensemble_saliency
    df_meta.to_csv(os.path.join(SAVE_DIR, "ensemble_snp_saliency.csv"), index=False)

    # 2. 粗粒度：Patch 级别的双指标 (用于画 象限图)
    patch_stats = df_meta.groupby('Patch_ID').agg(
        Saliency_Mean=('Saliency', 'mean'),
        Saliency_Max=('Saliency', 'max'),
        Chr=('Chromosome', lambda x: x.mode()[0]),  # 取众数作为该块所在的染色体
        Pos_Start=('Position', 'min'),
        Pos_End=('Position', 'max')
    ).reset_index()
    patch_stats['Hub_Score'] = hub_scores
    patch_stats.to_csv(os.path.join(SAVE_DIR, "ensemble_patch_metrics.csv"), index=False)

    # 3. 注意力互作矩阵 (用于画 Heatmap)
    np.save(os.path.join(SAVE_DIR, "ensemble_attention_map.npy"), ensemble_attention)

    print("=" * 60)
    print(f"  提取完成！所有分析数据已存储于: {SAVE_DIR}/")
    print(f"  -> 您现在可以运行您的 'hub_analysis.py' 来生成双指标象限图了！")
    print("=" * 60)


if __name__ == "__main__":
    extract_features()