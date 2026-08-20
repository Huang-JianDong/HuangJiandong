import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
# >>> 新增：混合精度加速模块 <<<
from torch.cuda.amp import autocast, GradScaler
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
import copy
import os
import warnings
from sklearn.impute import SimpleImputer

warnings.filterwarnings('ignore')

# ================= 全局配置 =================
X_FILE = "../00_Data/X_train_unbiased_42k.npy"
Y_FILE = "../00_Data/y_train_EW.npy"
SPLIT_FILE = "../00_Data/cv_splits.npy"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

SAVE_ROOT = "GPAT_v6_Final_Results"
WEIGHTS_DIR = os.path.join(SAVE_ROOT, "weights")
PREDS_DIR = os.path.join(SAVE_ROOT, "predictions")  # 新增预测值保存目录
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(PREDS_DIR, exist_ok=True)

CONFIG = {
    'n_seeds': 5,
    'batch_size': 1024,
    'lr_stage1': 0.0005,
    'lr_stage2': 0.001,
    'epochs_stage1': 150,
    'epochs_stage2': 50,
    'd_model': 128,
    'n_heads': 4,
    'patch_size': 600,
    'dropout': 0.4,
    'mixup_alpha': 0.4,
    'patience': 15
}


# ================= 1. G-PAT v6 架构 (保持不变) =================
class GatedPatchEmbedding(nn.Module):
    def __init__(self, patch_size, d_model, dropout=0.1):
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
    def __init__(self, n_markers, config):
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


# ================= 2. 损失函数 (保持不变) =================
def variance_calibration_loss(y_pred, y_true, epoch, max_epochs):
    base_loss = F.huber_loss(y_pred, y_true, reduction='none')
    z_score = torch.abs((y_true - y_true.mean()) / (y_true.std() + 1e-8))
    weights = 1.0 + 1.5 * torch.clamp(z_score / 2.0, 0, 1)
    weighted_huber = (weights * base_loss).mean()
    var_pred = y_pred.var() if y_pred.size(0) > 1 else torch.tensor(0.0, device=y_pred.device)
    var_true = y_true.var() if y_true.size(0) > 1 else torch.tensor(0.0, device=y_true.device)
    vcl_loss = torch.abs(var_pred - var_true)
    lambda_vcl = min(1.0, epoch / (max_epochs * 0.5))
    return weighted_huber + lambda_vcl * vcl_loss


def mixup_data(x, y, alpha=0.4, device='cuda'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    index = torch.randperm(x.size(0)).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_huber_loss(pred, y_a, y_b, lam):
    return lam * F.huber_loss(pred, y_a) + (1 - lam) * F.huber_loss(pred, y_b)


def calculate_metrics(y_true, y_pred):
    # 强制精度转换，防止极值溢出
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if np.std(y_pred) < 1e-9: return {'PCC': 0, 'R2': 0, 'RMSE': 0, 'CCC': 0, 'VarRatio': 0}

    pcc = pearsonr(y_true, y_pred)[0]
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    cor = np.corrcoef(y_true, y_pred)[0][1]
    mean_true, mean_pred = np.mean(y_true), np.mean(y_pred)
    var_true, var_pred = np.var(y_true), np.var(y_pred)
    ccc = (2 * cor * np.std(y_true) * np.std(y_pred)) / (var_true + var_pred + (mean_true - mean_pred) ** 2 + 1e-8)
    var_ratio = var_pred / (var_true + 1e-8)
    return {'PCC': pcc, 'R2': r2, 'RMSE': rmse, 'CCC': ccc, 'VarRatio': var_ratio}


# ================= 3. 极速主训练程序 =================
def run_ensemble_save_turbo():
    print(f"[*] Loading Data...")
    X_full = np.load(X_FILE, mmap_mode='r')
    y_full = np.load(Y_FILE)
    splits = np.load(SPLIT_FILE, allow_pickle=True)

    all_metrics_s1 = []  # 记录一阶段指标
    all_metrics_s2 = []  # 记录二阶段指标
    all_folds_predictions = []  # 记录所有的预测数据

    print(f"\n[*] Starting GPAT v6 TURBO Ensemble Training (Patch={CONFIG['patch_size']})...")

    for fold, split_data in enumerate(splits):
        print(f"\n" + "=" * 50)
        print(f">>> Fold {fold + 1}/{len(splits)}")
        print("=" * 50)

        train_full_idx, test_idx = split_data['train'], split_data['val']
        X_train_raw = X_full[train_full_idx]
        X_test_raw = X_full[test_idx]

        imputer = SimpleImputer(strategy='mean')
        scaler_x = StandardScaler()
        scaler_y = StandardScaler()

        X_train_full_scaled = scaler_x.fit_transform(imputer.fit_transform(X_train_raw))
        X_test_scaled = scaler_x.transform(imputer.transform(X_test_raw))
        y_train_full_scaled = scaler_y.fit_transform(y_full[train_full_idx].reshape(-1, 1)).flatten()

        t_X_test = torch.tensor(X_test_scaled).float().to(DEVICE)

        ensemble_preds_s1 = []  # 保存 Seed 级别的 S1 预测
        ensemble_preds_s2 = []  # 保存 Seed 级别的 S2 预测
        seed_gates = []

        for seed in range(CONFIG['n_seeds']):
            print(f"  [Seed {seed + 1}/{CONFIG['n_seeds']}] Training...", end="", flush=True)
            torch.manual_seed(seed + fold * 100)
            np.random.seed(seed + fold * 100)

            in_train_idx, in_val_idx = train_test_split(np.arange(len(train_full_idx)), test_size=0.2,
                                                        random_state=seed)

            t_X_train = torch.tensor(X_train_full_scaled[in_train_idx]).float().to(DEVICE)
            t_y_train = torch.tensor(y_train_full_scaled[in_train_idx]).float().view(-1, 1).to(DEVICE)
            t_X_val = torch.tensor(X_train_full_scaled[in_val_idx]).float().to(DEVICE)
            t_y_val = torch.tensor(y_train_full_scaled[in_val_idx]).float().view(-1, 1).to(DEVICE)

            train_loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(t_X_train, t_y_train), batch_size=CONFIG['batch_size'], shuffle=True
            )

            model = GPAT_v6_DualTrack(n_markers=X_full.shape[1], config=CONFIG).to(DEVICE)

            linear_params, transformer_params = [], []
            for name, param in model.named_parameters():
                if "additive_base" in name:
                    linear_params.append(param)
                else:
                    transformer_params.append(param)

            penalty = min(0.2, 200 / len(in_train_idx))
            optimizer = optim.AdamW([
                {'params': linear_params, 'weight_decay': 1e-4},
                {'params': transformer_params, 'weight_decay': penalty}
            ], lr=CONFIG['lr_stage1'])

            scaler = GradScaler()

            # ================= STAGE 1: MSE + Mixup =================
            best_val_loss = float('inf')
            best_wts = None
            patience_counter = 0

            for epoch in range(CONFIG['epochs_stage1']):
                model.train()
                for bx, by in train_loader:
                    optimizer.zero_grad(set_to_none=True)
                    mixed_x, y_a, y_b, lam = mixup_data(bx, by, CONFIG['mixup_alpha'], DEVICE)
                    with autocast():
                        loss = mixup_huber_loss(model(mixed_x), y_a, y_b, lam)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                model.eval()
                with torch.no_grad(), autocast():
                    val_pred = model(t_X_val)
                    val_loss = F.huber_loss(val_pred, t_y_val).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_wts = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= CONFIG['patience']: break

            model.load_state_dict(best_wts)

            # >>> 新增：记录 Stage 1 结束时的预测值 <<<
            model.eval()
            with torch.no_grad(), autocast():
                # 注意加了 .float() 防止半精度溢出
                pred_seed_s1 = model(t_X_test).float().cpu().numpy().flatten()
            ensemble_preds_s1.append(pred_seed_s1)

            # ================= STAGE 2: VCL (No Mixup) =================
            for name, param in model.named_parameters():
                if "additive_base" not in name and "interaction_head" not in name and "alpha_gate" not in name:
                    param.requires_grad = False

            opt2 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG['lr_stage2'])

            for epoch in range(CONFIG['epochs_stage2']):
                model.train()
                for bx, by in train_loader:
                    opt2.zero_grad(set_to_none=True)
                    with autocast():
                        loss = variance_calibration_loss(model(bx), by, epoch, CONFIG['epochs_stage2'])
                    scaler.scale(loss).backward()
                    scaler.step(opt2)
                    scaler.update()

            # 保存最终的最佳权重 (后续提特征用)
            weight_filename = f"GPATv6_Fold{fold + 1}_Seed{seed}.pth"
            torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, weight_filename))

            # >>> 记录 Stage 2 结束时的预测值 <<<
            model.eval()
            with torch.no_grad(), autocast():
                pred_seed_s2 = model(t_X_test).float().cpu().numpy().flatten()
                gate_val = torch.sigmoid(model.alpha_gate).item()

            ensemble_preds_s2.append(pred_seed_s2)
            seed_gates.append(gate_val)
            print(f" Done. (Val Loss: {best_val_loss:.4f} | Gate: {gate_val:.4f})")
            torch.cuda.empty_cache()

        # --- Fold 级别集成评估 (Stage 1 vs Stage 2) ---
        y_true_fold = y_full[test_idx]

        # Stage 1 集成与反标准化
        avg_pred_s1 = np.mean(ensemble_preds_s1, axis=0)
        final_pred_s1 = scaler_y.inverse_transform(avg_pred_s1.reshape(-1, 1)).flatten()
        m1 = calculate_metrics(y_true_fold, final_pred_s1)
        m1['Fold'] = fold + 1
        all_metrics_s1.append(m1)

        # Stage 2 集成与反标准化
        avg_pred_s2 = np.mean(ensemble_preds_s2, axis=0)
        final_pred_s2 = scaler_y.inverse_transform(avg_pred_s2.reshape(-1, 1)).flatten()
        m2 = calculate_metrics(y_true_fold, final_pred_s2)
        m2['Fold'] = fold + 1
        all_metrics_s2.append(m2)

        print(f"  -> Fold {fold + 1} [Stage 1] PCC: {m1['PCC']:.4f} | VarRatio: {m1['VarRatio']:.4f}")
        print(f"  -> Fold {fold + 1} [Stage 2] PCC: {m2['PCC']:.4f} | VarRatio: {m2['VarRatio']:.4f}")

        # 保存该 Fold 下的样本预测明细
        df_fold_preds = pd.DataFrame({
            'Fold': fold + 1,
            'Sample_Idx': test_idx,
            'True_Value': y_true_fold,
            'Pred_Stage1': final_pred_s1,
            'Pred_Stage2': final_pred_s2
        })
        all_folds_predictions.append(df_fold_preds)

    # ================= 结果汇总与保存 =================
    # 1. 保存两阶段指标
    df_m1 = pd.DataFrame(all_metrics_s1)
    df_m2 = pd.DataFrame(all_metrics_s2)
    df_m1.to_csv(os.path.join(SAVE_ROOT, "metrics_folds_Stage1.csv"), index=False)
    df_m2.to_csv(os.path.join(SAVE_ROOT, "metrics_folds_Stage2.csv"), index=False)

    # 2. 保存全局预测明细 (画散点图与密度图的神器)
    df_all_preds = pd.concat(all_folds_predictions, ignore_index=True)
    df_all_preds.to_csv(os.path.join(PREDS_DIR, "all_folds_predictions_S1_vs_S2.csv"), index=False)

    print("\n" + "=" * 80)
    print("       G-PAT v6 Final Results Summary (Stage 1 vs Stage 2)")
    print("=" * 80)
    print("【Stage 1 (MSE/Huber) 均值】:")
    for col in ['PCC', 'R2', 'RMSE', 'CCC', 'VarRatio']:
        print(f"  {col:<10} | {df_m1[col].mean():.4f} ± {df_m1[col].std():.4f}")

    print("\n【Stage 2 (VCL 校准) 均值】:")
    for col in ['PCC', 'R2', 'RMSE', 'CCC', 'VarRatio']:
        print(f"  {col:<10} | {df_m2[col].mean():.4f} ± {df_m2[col].std():.4f}")

    print(f"\n[*] 预测数据已保存至 {PREDS_DIR}/all_folds_predictions_S1_vs_S2.csv")
    print(f"[*] 模型权重已保存至 {WEIGHTS_DIR}/，准备进行生物学验证！")


if __name__ == "__main__":
    run_ensemble_save_turbo()
