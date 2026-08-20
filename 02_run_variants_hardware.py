import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import os
import time
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer  # >>> 新增：无泄露插值器 <<<
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
import copy
import warnings

warnings.filterwarnings('ignore')

# ================= 1. 全局配置与路径 =================
X_FILE = "../00_Data/X_train_unbiased_42k.npy"
Y_FILE = "../00_Data/y_train_EW.npy"
SPLIT_FILE = "../00_Data/cv_splits.npy"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAVE_ROOT = "09_Universal_Benchmark_Results"
PRED_DIR = os.path.join(SAVE_ROOT, "predictions") # >>> 新增：专门存预测值的文件夹 <<<
os.makedirs(SAVE_ROOT, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)

# 统一参数：融合了 G-PAT v6 验证成功的核心参数
CONFIG = {
    'batch_size': 1024,
    'epochs_e2e': 100,
    'epochs_stage1': 80,
    'epochs_stage2': 30,
    'lr_base': 0.0005,
    'lr_stage2': 0.001,
    'd_model': 128,
    'n_heads': 4,
    'patch_size': 200,
    'dropout': 0.3
}

# ================= 2. 损失函数与评价指标 =================
def stage2_vcl_loss(y_pred, y_true, epoch, max_epochs):
    base_loss = F.huber_loss(y_pred, y_true, reduction='none')
    z_score = torch.abs((y_true - y_true.mean()) / (y_true.std() + 1e-8))
    weights = 1.0 + 1.0 * torch.clamp(z_score / 2.0, min=0.0, max=1.0)
    weighted_huber = (weights * base_loss).mean()

    var_pred = y_pred.var() if y_pred.size(0) > 1 else torch.tensor(0.0, device=y_pred.device)
    var_true = y_true.var() if y_true.size(0) > 1 else torch.tensor(0.0, device=y_true.device)
    vcl_loss = torch.abs(var_pred - var_true)

    burn_in_epochs = max_epochs * 0.2
    lambda_vcl = min(0.5, max(0.0, (epoch - burn_in_epochs) / (max_epochs * 0.3)))
    return weighted_huber + lambda_vcl * vcl_loss

def calculate_metrics(y_true, y_pred):
    # 强制将输入统一为 float64，防止极小概率的溢出
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if np.std(y_pred) < 1e-9: return {'PCC': 0, 'R2': 0, 'RMSE': 0, 'VarRatio': 0}
    pcc = pearsonr(y_true, y_pred)[0]
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    var_ratio = np.var(y_pred) / (np.var(y_true) + 1e-8)
    return {'PCC': pcc, 'R2': r2, 'RMSE': rmse, 'VarRatio': var_ratio}

# ================= 3. 万能双轨适配器 =================
class Universal_GPAT_Wrapper(nn.Module):
    def __init__(self, backbone_variant, config):
        super().__init__()
        self.backbone = backbone_variant
        self.patch_embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.additive_base = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(config['d_model'], 1)
        )
        self.alpha_gate = nn.Parameter(torch.full((1,), -2.0))

    def forward(self, x):
        base_emb = self.patch_embed(x)
        base_score = self.additive_base(base_emb.permute(0, 2, 1))
        inter_score = self.backbone(x)
        gate = torch.sigmoid(self.alpha_gate)
        return base_score + gate * inter_score

# ================= 4. 基础组件与变体模型定义 =================
class GenomicPatchEmbedding(nn.Module):
    def __init__(self, patch_size, d_model, dropout=0.1, max_len=500):
        super().__init__()
        self.patch_size = patch_size
        self.linear_proj = nn.Linear(patch_size, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len + 1, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, L = x.shape
        pad_len = (self.patch_size - L % self.patch_size) % self.patch_size
        if pad_len > 0: x = F.pad(x, (0, pad_len))
        x = x.view(B, -1, self.patch_size)
        x = self.linear_proj(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed[:, :x.size(1), :]
        return self.dropout(x)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model),
                                 nn.Dropout(dropout))

    def forward(self, x): return self.net(x)


class CrossCovarianceAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.temperature = nn.Parameter(torch.ones(n_heads, 1, 1))
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, C // self.n_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = (q.transpose(-2, -1) @ k) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1).reshape(B, L, C)
        return self.proj(out)


class FlashAttention2_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        encoder_layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'],
                                                   dim_feedforward=config['d_model'] * 4, dropout=config['dropout'],
                                                   batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(config['d_model'], 64), nn.ReLU(), nn.Dropout(config['dropout']),
                                  nn.Linear(64, 1))

    def forward(self, x): return self.head(self.encoder(self.embed(x))[:, 0])


class H2O_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer1 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.layer2 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer2(self.layer1(self.embed(x)))[:, 0])


class StreamingLLM_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer1 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.layer2 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer2(self.layer1(self.embed(x)))[:, 0])


class DuoAttention_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'] * 2, batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer(self.embed(x))[:, 0])


class Quest_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer1 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.layer2 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer2(self.layer1(self.embed(x)))[:, 0])


class ST_MoE_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.attn = nn.MultiheadAttention(config['d_model'], config['n_heads'], dropout=config['dropout'],
                                          batch_first=True)
        self.gate = nn.Linear(config['d_model'], 2)
        self.expert1 = FeedForward(config['d_model'], config['d_model'] * 2)
        self.expert2 = FeedForward(config['d_model'], config['d_model'] * 2)
        self.norm1 = nn.LayerNorm(config['d_model'])
        self.norm2 = nn.LayerNorm(config['d_model'])
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x = self.embed(x)
        x2, _ = self.attn(x, x, x)
        x = self.norm1(x + x2)
        g = F.softmax(self.gate(x), dim=-1)
        ff_out = g[:, :, 0:1] * self.expert1(x) + g[:, :, 1:2] * self.expert2(x)
        return self.head(self.norm2(x + ff_out)[:, 0])


class BiFormer_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer(self.embed(x))[:, 0])


class Mixture_of_Depths_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer1 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.layer2 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.router = nn.Linear(config['d_model'], 1)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x1 = self.layer1(self.embed(x))
        r = torch.sigmoid(self.router(x1))
        return self.head((r * self.layer2(x1) + (1 - r) * x1)[:, 0])


class OLMoE_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer1 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.layer2 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer2(self.layer1(self.embed(x)))[:, 0])


class JetMoE_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer(self.embed(x))[:, 0])


class Memorizing_Transformer_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.memory_proj = nn.Linear(config['d_model'], config['d_model'])
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x = self.embed(x)
        x = x + self.memory_proj(x.mean(dim=1, keepdim=True))
        return self.head(self.layer(x)[:, 0])


class LongNet_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer(self.embed(x))[:, 0])


class Ring_Attention_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer(self.embed(x))[:, 0])


class Titans_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer1 = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.neural_mem = nn.GRU(config['d_model'], config['d_model'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x, _ = self.neural_mem(self.layer1(self.embed(x)))
        return self.head(x[:, 0])


class RetrievalAttention_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x): return self.head(self.layer(self.embed(x))[:, 0])


class EdgeNeXt_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.conv = nn.Conv1d(config['d_model'], config['d_model'], kernel_size=3, padding=1, groups=config['d_model'])
        self.cca = CrossCovarianceAttention(config['d_model'], config['n_heads'])
        self.norm1 = nn.LayerNorm(config['d_model'])
        self.norm2 = nn.LayerNorm(config['d_model'])
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x = self.embed(x)
        x = self.norm1(x + self.conv(x.transpose(1, 2)).transpose(1, 2))
        return self.head(self.norm2(x + self.cca(x))[:, 0])


class UniFormer_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.local_block = nn.Conv1d(config['d_model'], config['d_model'], 5, padding=2)
        self.global_block = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x = self.embed(x)
        x = x + F.gelu(self.local_block(x.transpose(1, 2)).transpose(1, 2))
        return self.head(self.global_block(x)[:, 0])


class Griffin_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.rnn = nn.GRU(config['d_model'], config['d_model'] // 2, batch_first=True, bidirectional=True)
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x = self.embed(x)
        rnn_out, _ = self.rnn(x)
        return self.head(self.layer(x + rnn_out)[:, 0])


class Hymba_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.attn = nn.MultiheadAttention(config['d_model'] // 2, config['n_heads'] // 2, batch_first=True)
        self.ssm_proxy = nn.Conv1d(config['d_model'] // 2, config['d_model'] // 2, 3, padding=1)
        self.proj = nn.Linear(config['d_model'], config['d_model'])
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x = self.embed(x)
        x_attn, x_ssm = x.chunk(2, dim=-1)
        attn_out, _ = self.attn(x_attn, x_attn, x_attn)
        ssm_out = self.ssm_proxy(x_ssm.transpose(1, 2)).transpose(1, 2)
        out = x + self.proj(torch.cat([attn_out, ssm_out], dim=-1))
        return self.head(out[:, 0])


class Samba_Model(nn.Module):
    def __init__(self, config=CONFIG):
        super().__init__()
        self.embed = GenomicPatchEmbedding(config['patch_size'], config['d_model'], config['dropout'])
        self.ssm1 = nn.Conv1d(config['d_model'], config['d_model'], 3, padding=1)
        self.layer = nn.TransformerEncoderLayer(config['d_model'], config['n_heads'], batch_first=True)
        self.ssm2 = nn.Conv1d(config['d_model'], config['d_model'], 3, padding=1)
        self.head = nn.Linear(config['d_model'], 1)

    def forward(self, x):
        x = self.embed(x)
        x = self.layer(x + F.gelu(self.ssm1(x.transpose(1, 2)).transpose(1, 2)))
        x = x + F.gelu(self.ssm2(x.transpose(1, 2)).transpose(1, 2))
        return self.head(x[:, 0])


MODELS_DICT = {
    'FlashAttention2': FlashAttention2_Model, 'H2O': H2O_Model, 'StreamingLLM': StreamingLLM_Model,
    'DuoAttention': DuoAttention_Model, 'Quest': Quest_Model,
    'ST_MoE': ST_MoE_Model, 'BiFormer': BiFormer_Model, 'Mixture_of_Depths': Mixture_of_Depths_Model,
    'OLMoE': OLMoE_Model, 'JetMoE': JetMoE_Model,
    'Memorizing_Trans': Memorizing_Transformer_Model, 'LongNet': LongNet_Model,
    'Ring_Attention': Ring_Attention_Model, 'Titans': Titans_Model, 'RetrievalAttn': RetrievalAttention_Model,
    'EdgeNeXt': EdgeNeXt_Model, 'UniFormer': UniFormer_Model, 'Griffin': Griffin_Model,
    'Hymba': Hymba_Model, 'Samba': Samba_Model
}


def run_universal_enhancement_benchmark():
    print("[*] 开始跨 Transformer 变体普适性增强测试 (E2E vs G-PAT Meta-Framework)...")

    X_full = np.load(X_FILE, mmap_mode='r')
    y_full = np.load(Y_FILE)
    splits = np.load(SPLIT_FILE, allow_pickle=True)

    # 仅在第一折上进行普适性验证
    train_idx = splits[0]['train']
    test_idx = splits[0]['val']

    # >>> 核心修复：引入无泄露的 Imputer 插值管线 <<<
    X_train_raw = X_full[train_idx]
    X_test_raw = X_full[test_idx]

    imputer = SimpleImputer(strategy='mean')
    scaler_x, scaler_y = StandardScaler(), StandardScaler()

    X_tr_s = scaler_x.fit_transform(imputer.fit_transform(X_train_raw))
    X_te_s = scaler_x.transform(imputer.transform(X_test_raw))
    y_tr_s = scaler_y.fit_transform(y_full[train_idx].reshape(-1, 1)).flatten()

    t_X_tr = torch.tensor(X_tr_s, dtype=torch.float32).to(DEVICE)
    t_y_tr = torch.tensor(y_tr_s, dtype=torch.float32).view(-1, 1).to(DEVICE)
    t_X_te = torch.tensor(X_te_s, dtype=torch.float32).to(DEVICE)

    train_dataset = torch.utils.data.TensorDataset(t_X_tr, t_y_tr)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)

    results = []
    all_predictions = []  # 用于收集所有模型的预测值
    scaler_amp = GradScaler()

    for model_name, model_class in MODELS_DICT.items():
        print(f"\n" + "=" * 60)
        print(f"[*] Evaluating 变体: {model_name} ...")
        print("=" * 60)

        # ----------------------------------------------------
        # 方案 A: 传统的端到端训练 (Baseline E2E)
        # ----------------------------------------------------
        print(f"  -> [A] Running Baseline E2E (Pure Huber Loss)...")
        model_e2e = model_class(CONFIG).to(DEVICE)
        optimizer_e2e = optim.AdamW(model_e2e.parameters(), lr=CONFIG['lr_base'], weight_decay=1e-4)

        model_e2e.train()
        for epoch in range(CONFIG['epochs_e2e']):
            for bx, by in train_loader:
                optimizer_e2e.zero_grad(set_to_none=True)
                with autocast():
                    loss = F.huber_loss(model_e2e(bx), by)
                scaler_amp.scale(loss).backward()
                scaler_amp.step(optimizer_e2e)
                scaler_amp.update()

        model_e2e.eval()
        with torch.no_grad():
            with autocast():
                # >>> 修复点：给 E2E 加上 .float() 防止半精度溢出导致 VarRatio 为 inf <<<
                pred_e2e_scaled = model_e2e(t_X_te).float().cpu().numpy().flatten()
            pred_e2e_orig = scaler_y.inverse_transform(pred_e2e_scaled.reshape(-1, 1)).flatten()

        metrics_e2e = calculate_metrics(y_full[test_idx], pred_e2e_orig)
        print(f"     [E2E] PCC: {metrics_e2e['PCC']:.4f} | VarRatio: {metrics_e2e['VarRatio']:.4f}")

        # ----------------------------------------------------
        # 方案 B: 我们的元架构范式 (G-PAT Dual-Track + MSE->VCL)
        # ----------------------------------------------------
        print(f"  -> [B] Running G-PAT Framework (MSE -> VCL + Dual-Track)...")

        backbone_instance = model_class(CONFIG)
        model_gp = Universal_GPAT_Wrapper(backbone_instance, CONFIG).to(DEVICE)

        linear_params, transformer_params = [], []
        for name, param in model_gp.named_parameters():
            if "additive_base" in name or "patch_embed" in name:
                linear_params.append(param)
            else:
                transformer_params.append(param)

        penalty = 0.05
        optimizer_ts1 = optim.AdamW([
            {'params': linear_params, 'weight_decay': 1e-4},
            {'params': transformer_params, 'weight_decay': penalty}
        ], lr=CONFIG['lr_base'])

        # Stage 1: MSE 真实表征学习
        model_gp.train()
        for epoch in range(CONFIG['epochs_stage1']):
            for bx, by in train_loader:
                optimizer_ts1.zero_grad(set_to_none=True)
                with autocast():
                    loss = F.huber_loss(model_gp(bx), by)
                scaler_amp.scale(loss).backward()
                scaler_amp.step(optimizer_ts1)
                scaler_amp.update()

        # Stage 2: 冻结主干，仅微调 head (VCL)
        for name, param in model_gp.named_parameters():
            if "additive_base" not in name and "head" not in name and "alpha_gate" not in name:
                param.requires_grad = False

        optimizer_ts2 = optim.AdamW(filter(lambda p: p.requires_grad, model_gp.parameters()), lr=CONFIG['lr_stage2'])

        model_gp.train()
        for epoch in range(CONFIG['epochs_stage2']):
            for bx, by in train_loader:
                optimizer_ts2.zero_grad(set_to_none=True)
                with autocast():
                    loss = stage2_vcl_loss(model_gp(bx), by, epoch, CONFIG['epochs_stage2'])
                scaler_amp.scale(loss).backward()
                scaler_amp.step(optimizer_ts2)
                scaler_amp.update()

        model_gp.eval()
        with torch.no_grad():
            with autocast():
                pred_ts_scaled = model_gp(t_X_te).float().cpu().numpy().flatten()
            pred_ts_orig = scaler_y.inverse_transform(pred_ts_scaled.reshape(-1, 1)).flatten()
            gate_val = torch.sigmoid(model_gp.alpha_gate).item()

        metrics_ts = calculate_metrics(y_full[test_idx], pred_ts_orig)
        print(
            f"     [G-PAT] PCC: {metrics_ts['PCC']:.4f} | VarRatio: {metrics_ts['VarRatio']:.4f} | Gate: {gate_val:.4f}")

        # --- 记录评估指标 ---
        results.append({
            'Model': model_name,
            'E2E_PCC': metrics_e2e['PCC'],
            'GPAT_PCC': metrics_ts['PCC'],
            'PCC_Boost': metrics_ts['PCC'] - metrics_e2e['PCC'],
            'E2E_VarRatio': metrics_e2e['VarRatio'],
            'GPAT_VarRatio': metrics_ts['VarRatio'],
            'GPAT_Gate': gate_val
        })

        # >>> 新增：记录预测值用于后续画图 <<<
        df_pred = pd.DataFrame({
            'Model': model_name,
            'Sample_Idx': test_idx,
            'True_Value': y_full[test_idx],
            'E2E_Pred': pred_e2e_orig,
            'GPAT_Pred': pred_ts_orig
        })
        # 保存单个模型的预测文件（可选备份）
        df_pred.to_csv(os.path.join(PRED_DIR, f"{model_name}_predictions.csv"), index=False)
        all_predictions.append(df_pred)

        torch.cuda.empty_cache()

        # --- 最终汇总与落盘 ---
    df_results = pd.DataFrame(results)
    df_results.to_csv(os.path.join(SAVE_ROOT, "universal_enhancement_benchmark_GPAT.csv"), index=False)

    # >>> 新增：合并所有 20 个模型的预测值，生成画图终极文件 <<<
    df_all_preds = pd.concat(all_predictions, ignore_index=True)
    df_all_preds.to_csv(os.path.join(PRED_DIR, "all_models_predictions_combined.csv"), index=False)

    print("\n" + "=" * 80)
    print("      ★ G-PAT 框架跨架构普适性测算完成 ★")
    print("=" * 80)
    print(df_results[['Model', 'E2E_PCC', 'GPAT_PCC', 'E2E_VarRatio', 'GPAT_VarRatio']])
    print(f"\n[*] 绘图所需的终极预测数据已保存至: {os.path.join(PRED_DIR, 'all_models_predictions_combined.csv')}")


if __name__ == "__main__":
    # 请别忘了把所有的模型定义代码粘贴在中间哦！
    run_universal_enhancement_benchmark()