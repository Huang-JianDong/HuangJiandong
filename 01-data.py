import numpy as np
import lightgbm as lgb
import os
import warnings

warnings.filterwarnings('ignore')

# 路径配置
X_FILE = "../00_Data/X_train_unbiased_42k.npy"
Y_FILE = "../00_Data/y_train_EW.npy"
SPLIT_FILE = "../00_Data/cv_splits.npy"
SAVE_DIR = "../01_Baselines_Results"
os.makedirs(SAVE_DIR, exist_ok=True)


def extract_lightgbm_saliency():
    print("[*] 正在加载数据...")
    X_full = np.load(X_FILE, mmap_mode='r')
    y_full = np.load(Y_FILE)
    splits = np.load(SPLIT_FILE, allow_pickle=True)

    # 仅使用 Fold 0 提取特征
    train_idx = splits[0]['train']
    X_tr, y_tr = X_full[train_idx], y_full[train_idx]

    print("[*] 正在训练 LightGBM (提取全局特征重要性)...")
    # 使用简单的参数快速拟合
    model = lgb.LGBMRegressor(n_estimators=100, learning_rate=0.05, n_jobs=-1, verbose=-1)
    model.fit(X_tr, y_tr)

    print("[*] 提取 1D Saliency 并转换为 211 个 Patch 维度...")
    importance = model.feature_importances_

    # 因为真实的 SNP 数量可能是 42129 等，不足 42200 的部分进行 0 填充
    padded = np.zeros(42200)
    length_to_copy = min(len(importance), 42200)
    padded[:length_to_copy] = importance[:length_to_copy]

    # 聚合到 211 个 Patch (每个 Patch 200 个 SNP)
    patch_saliency = padded.reshape(211, 200).mean(axis=1)

    save_path = os.path.join(SAVE_DIR, "saliency_1d.npy")
    np.save(save_path, patch_saliency)
    print(f"[*] 成功！真实的 1D 加性效应权重已保存至: {save_path}")


if __name__ == "__main__":
    extract_lightgbm_saliency()