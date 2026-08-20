import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import patches
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm
import os
import glob
import re
import warnings

warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', message='.*meta NOT subset.*')
warnings.filterwarnings('ignore', message='.*not a subset.*')


# ================= 1. 全局样式 =================
def setup_fonts():
    font_names = [f.name for f in fm.fontManager.ttflist]
    target_font = 'Times New Roman'
    if target_font not in font_names:
        target_font = 'DejaVu Serif' if 'DejaVu Serif' in font_names else 'serif'
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': [target_font], 'pdf.fonttype': 42,
        'axes.unicode_minus': False, 'axes.labelsize': 16, 'axes.titlesize': 15,
        'xtick.labelsize': 16, 'ytick.labelsize': 16, 'legend.fontsize': 14
    })


setup_fonts()

SAVE_DIR = "Figure_2_2D_Masterpiece"
os.makedirs(SAVE_DIR, exist_ok=True)

CATEGORY_ORDER = ['Traditional', 'Machine Learning', 'Sparse Attention', 'Routing MoE',
                  'Memory', 'Hybrid SSM', 'Standard Transformer', 'Ours (G-PAT)']
CATEGORY_PALETTE = {
    'Traditional': '#A9B2C3', 'Machine Learning': '#F4B183', 'Sparse Attention': '#8EB89B',
    'Routing MoE': '#DDE290', 'Memory': '#B0A0C5', 'Hybrid SSM': '#D7817A',
    'Standard Transformer': '#E74C3C', 'Ours (G-PAT)': '#C00000', 'Ground Truth': '#7F7F7F'
}

MODEL_CATEGORIES = {
    'Additive ridge': 'Traditional', 'ElasticNet': 'Traditional', 'Lasso': 'Traditional',
    'Linear SVR': 'Machine Learning', 'Random Forest': 'Machine Learning',
    'LightGBM': 'Machine Learning', 'SNN': 'Machine Learning', 'CNN': 'Machine Learning',
    'FlashAttention2': 'Sparse Attention', 'H2O': 'Sparse Attention',
    'StreamingLLM': 'Sparse Attention', 'DuoAttention': 'Sparse Attention', 'Quest': 'Sparse Attention',
    'ST MoE': 'Routing MoE', 'BiFormer': 'Routing MoE', 'Mixture of Depths': 'Routing MoE',
    'OLMoE': 'Routing MoE', 'JetMoE': 'Routing MoE',
    'Memorizing Trans': 'Memory', 'Memorizing Transformer': 'Memory',  # ← 新增
    'LongNet': 'Memory', 'Ring Attention': 'Memory',
    'Titans': 'Memory', 'RetrievalAttn': 'Memory',
    'EdgeNeXt': 'Hybrid SSM', 'UniFormer': 'Hybrid SSM', 'Griffin': 'Hybrid SSM',
    'Hymba': 'Hybrid SSM', 'Samba': 'Hybrid SSM', 'StandardViT': 'Hybrid SSM',
    'Standard Transformer': 'Standard Transformer'
}

def clean_model_name(name):
    name = str(name)
    name = re.sub(r'\s*\d{4}\s*', '', name)
    name = re.sub(r'\s*$$[^)]*$$', '', name)
    name = name.replace("_", " ").strip()
    if "GBLUP" in name: return "Additive ridge"
    if "Lasso" in name: return "Lasso"
    if "StandardViT1D" in name: return "StandardViT"
    if "RetrievalAttention" in name: return "RetrievalAttn"
    if "Memorizing" in name: return "Memorizing Trans"  # ← 新增: 统一归一化
    if "Transformer" in name and "Standard" not in name and "Memorizing" not in name:
        return "Standard Transformer"
    return name


# ================= 2. CPQ 计算体系 =================

def compute_skewness(x):
    x = x[~np.isnan(x)]
    m, s = np.mean(x), np.std(x)
    if s < 1e-10:
        return 0.0
    return float(np.mean(((x - m) / s) ** 3))


def compute_qsc(y_true, y_pred, K=99, beta=0.0, symmetric=False,
                tail_only=False, tail_cutoff=0.15):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) < 10:
        return np.nan
    p = np.linspace(1 / (K + 1), K / (K + 1), K)
    qt = np.quantile(y_true, p)
    qp = np.quantile(y_pred, p)
    iqr_t = np.percentile(qt, 75) - np.percentile(qt, 25)
    iqr_p = np.percentile(qp, 75) - np.percentile(qp, 25)
    if iqr_t < 1e-10 or iqr_p < 1e-10:
        return np.nan
    qt_s = (qt - np.median(qt)) / iqr_t
    qp_s = (qp - np.median(qp)) / iqr_p
    abs_diff = np.abs(qt_s - qp_s)
    if tail_only:
        tail_mask = (p < tail_cutoff) | (p > (1 - tail_cutoff))
        if tail_mask.sum() < 2:
            return np.nan
        p = p[tail_mask]
        abs_diff = abs_diff[tail_mask]
    if beta > 0:
        weights = np.abs(p - 0.5) ** beta if symmetric else p ** beta
        wmad = np.sum(weights * abs_diff) / np.sum(weights)
    else:
        wmad = np.mean(abs_diff)
    return 1.0 / (1.0 + wmad)


def compute_cpq(values):
    n = len(values)
    if n < 2:
        return np.nan
    values = [max(0, min(1, v)) for v in values]
    total = sum(values[k] * values[(k + 1) % n] for k in range(n))
    return total / n


def compute_ccc(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) < 2:
        return np.nan
    rho = np.corrcoef(y_true, y_pred)[0, 1]
    mean_t, mean_p = np.mean(y_true), np.mean(y_pred)
    var_t, var_p = np.var(y_true), np.var(y_pred)
    denom = var_t + var_p + (mean_t - mean_p) ** 2
    if denom < 1e-10:
        return np.nan
    return 2 * rho * np.sqrt(var_t) * np.sqrt(var_p) / denom


def compute_cpq_full(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) < 10:
        return {k: np.nan for k in [
            'CPQ', 'Dim_Ranking', 'Dim_Width', 'Dim_Skew',
            'Dim_Tail', 'Dim_Overall', 'VR', 'Skew_True', 'Skew_Pred',
            'Skew_Ratio', 'Skew_Concordance', 'QSC_raw', 'QSC_stw',
            'QSC_tail_stw', 'PCC', 'CCC']}

    pcc = np.corrcoef(y_true, y_pred)[0, 1]
    ccc = compute_ccc(y_true, y_pred)
    vr = np.var(y_pred) / (np.var(y_true) + 1e-8)
    width_fidelity = max(0.0, 1.0 - abs(1.0 - vr))
    skew_t = compute_skewness(y_true)
    skew_p = compute_skewness(y_pred)
    skew_ratio = abs(skew_p) / max(abs(skew_t), 0.01)
    skew_concordance = max(0.0, 1.0 - abs(1.0 - skew_ratio)) ** 2
    qsc_raw = compute_qsc(y_true, y_pred, beta=0.0)
    qsc_stw = compute_qsc(y_true, y_pred, beta=2.0, symmetric=True)
    qsc_tail_stw = compute_qsc(y_true, y_pred, beta=2.0, symmetric=True,
                                tail_only=True, tail_cutoff=0.15)
    v = [pcc, width_fidelity, skew_concordance, qsc_tail_stw, qsc_stw]
    cpq = compute_cpq(v)

    return {
        'PCC': pcc, 'CCC': ccc, 'VR': vr,
        'Dim_Ranking': pcc, 'Dim_Width': width_fidelity,
        'Dim_Skew': skew_concordance, 'Dim_Tail': qsc_tail_stw,
        'Dim_Overall': qsc_stw,
        'Skew_True': skew_t, 'Skew_Pred': skew_p,
        'Skew_Ratio': skew_ratio, 'Skew_Concordance': skew_concordance,
        'QSC_raw': qsc_raw, 'QSC_stw': qsc_stw,
        'QSC_tail_stw': qsc_tail_stw, 'CPQ': cpq,
    }


def compute_standard_metrics(t, p):
    """计算标准指标: PCC, CCC, MSE, VarRatio, Recall"""
    mask = ~(np.isnan(t) | np.isnan(p))
    t, p = t[mask], p[mask]
    if len(t) < 2:
        return {k: np.nan for k in ['PCC', 'CCC', 'MSE', 'VarRatio', 'Recall']}

    pcc = np.corrcoef(t, p)[0, 1]
    ccc = compute_ccc(t, p)
    mse = np.mean((t - p) ** 2)
    var_ratio = np.var(p) / (np.var(t) + 1e-8)

    true_top5 = np.percentile(t, 95)
    pred_top5 = np.percentile(p, 95)
    true_mask = t >= true_top5
    pred_mask = p >= pred_top5
    hits = np.sum(true_mask & pred_mask)
    recall = (hits / true_mask.sum()) * 100 if true_mask.sum() > 0 else 0

    return {'PCC': pcc, 'CCC': ccc, 'MSE': mse, 'VarRatio': var_ratio, 'Recall': recall}


# ================= 3. 数据加载 (校准前 + 校准后分离) =================

def load_real_data():
    """
    加载策略:
    - 校准前 (E2E): G-PAT Stage1, Transformer MSE_End2End, 传统模型原始预测
    - 校准后 (S2):  G-PAT Stage2, Transformer 校准后, 传统模型同校准前
    - CPQ: Fold 1 数据

    返回: df_metrics_e2e, df_metrics_cal, df_preds_e2e, df_preds_cal
    """
    print("[*] 正在加载真实模型预测数据...")

    v6_preds_path = "GPAT_v6_Final_Results/predictions/all_folds_predictions_S1_vs_S2.csv"
    bench_preds_dir = "../01_Baselines_Results/predictions/"
    trans_preds_path = "../02_Variants_Results/comparative_predictions.csv"
    models_combined_csv = "09_Universal_Benchmark_Results/predictions/all_models_predictions_combined.csv"

    if not os.path.exists(v6_preds_path):
        raise FileNotFoundError(f"找不到核心文件: {v6_preds_path}")

    # ==================== A. 收集所有预测数据 ====================
    # 结构: preds_e2e[model] = {'all': df, 'fold1': {'y': array, 'y_pred': array}}
    #        preds_cal[model] = {'all': df, 'fold1': {'y': array, 'y_pred': array}}

    preds_e2e = {}  # 校准前
    preds_cal = {}  # 校准后

    # ---- G-PAT ----
    df_v6 = pd.read_csv(v6_preds_path)
    # 校准前 (全部 5 折)
    preds_e2e['Ours (G-PAT)'] = {
        'all': pd.DataFrame({
            'True_Value': df_v6['True_Value'],
            'Pred_Value': df_v6['Pred_Stage1']
        }),
        'fold1': None
    }
    # 校准后 (全部 5 折)
    preds_cal['Ours (G-PAT)'] = {
        'all': pd.DataFrame({
            'True_Value': df_v6['True_Value'],
            'Pred_Value': df_v6['Pred_Stage2']
        }),
        'fold1': None
    }
    # Fold 1
    df_v6_f1 = df_v6[df_v6['Fold'] == 1]
    preds_e2e['Ours (G-PAT)']['fold1'] = {
        'y': df_v6_f1['True_Value'].values,
        'y_pred': df_v6_f1['Pred_Stage1'].values
    }
    preds_cal['Ours (G-PAT)']['fold1'] = {
        'y': df_v6_f1['True_Value'].values,
        'y_pred': df_v6_f1['Pred_Stage2'].values
    }
    print(f"  [+] G-PAT: {len(df_v6)} (all), {len(df_v6_f1)} (fold1)")

    # ---- 传统/ML 基线 ----
    # 传统模型没有校准, 校准前 = 校准后
    if os.path.exists(bench_preds_dir):
        for file in glob.glob(os.path.join(bench_preds_dir, "*_pred_true.csv")):
            m_name = clean_model_name(os.path.basename(file).replace("_pred_true.csv", ""))
            if "G-ViT" in m_name or "G-PAT" in m_name or "Transformer" in m_name:
                continue
            tmp = pd.read_csv(file).rename(
                columns={'y_true': 'True_Value', 'y_pred': 'Pred_Value'})

            # 全部数据
            df_all = tmp[['True_Value', 'Pred_Value']].dropna()
            # Fold 1
            df_f1 = tmp[tmp['Fold'] == 1][['True_Value', 'Pred_Value']].dropna() \
                if 'Fold' in tmp.columns else df_all

            entry = {
                'all': df_all,
                'fold1': {'y': df_f1['True_Value'].values,
                          'y_pred': df_f1['Pred_Value'].values}
            }
            preds_e2e[m_name] = entry
            preds_cal[m_name] = entry  # 传统模型: 校准前 = 校准后
        print(f"  [+] 传统/ML 基线: {len([k for k in preds_e2e if k != 'Ours (G-PAT)'])} models")

    # ---- Transformer 变体 ----
    trans_has_calibrated = False

    if os.path.exists(trans_preds_path):
        df_tp = pd.read_csv(trans_preds_path)

        # 校准前 (MSE_End2End, 全部折)
        df_e2e = df_tp[df_tp['Strategy'] == 'MSE_End2End'].copy()
        df_e2e['Model'] = df_e2e['Model'].apply(clean_model_name)
        for name, grp in df_e2e.groupby('Model'):
            grp = grp[['True_Value', 'Pred_Value']].dropna()
            preds_e2e[name] = {
                'all': grp,
                'fold1': None  # 稍后补充
            }

        # 校准前 Fold 1 (从 comparative_predictions.csv)
        df_tp_e2e_f1 = df_tp[df_tp['Strategy'] == 'MSE_End2End'].copy()
        if 'Fold' in df_tp_e2e_f1.columns:
            df_tp_e2e_f1 = df_tp_e2e_f1[df_tp_e2e_f1['Fold'] == 1]
        df_tp_e2e_f1['Model'] = df_tp_e2e_f1['Model'].apply(clean_model_name)
        for name, grp in df_tp_e2e_f1.groupby('Model'):
            if name in preds_e2e:
                grp = grp[['True_Value', 'Pred_Value']].dropna()
                preds_e2e[name]['fold1'] = {
                    'y': grp['True_Value'].values,
                    'y_pred': grp['Pred_Value'].values
                }
        print(f"  [+] Transformer E2E Fold 1: loaded")

        # 校准后: 尝试从 combined 加载
        if os.path.exists(models_combined_csv):
            df_all = pd.read_csv(models_combined_csv)
            mc = next((c for c in ['Model', 'model', 'Model_Name', 'model_name']
                        if c in df_all.columns), None)
            tc = next((c for c in ['True_Value', 'true_value', 'True', 'y_true']
                        if c in df_all.columns), None)
            cc = next((c for c in ['Pred_Stage2', 'GPAT_Pred', 'Pred_Calibrated',
                                    'Pred_2S', 'pred_cal', 'Calibrated']
                        if c in df_all.columns), None)
            if all([mc, tc, cc]):
                for name, grp in df_all.groupby(mc):
                    grp_clean = grp[[tc, cc]].dropna().rename(
                        columns={tc: 'True_Value', cc: 'Pred_Value'})
                    preds_cal[name] = {
                        'all': grp_clean,
                        'fold1': {
                            'y': grp[tc].dropna().values,
                            'y_pred': grp[cc].dropna().values
                        }
                    }
                trans_has_calibrated = True
                print(f"  [+] Transformer 校准后 (combined): loaded")
            else:
                print(f"  [!] combined 列名不匹配: {list(df_all.columns[:10])}")

        # 回退: 校准后从 comparative_predictions.csv 加载
        if not trans_has_calibrated:
            print("  [!] 回退: 从 comparative_predictions.csv 加载校准后数据")
            strategies = df_tp['Strategy'].unique().tolist()
            cal_strategies = [s for s in strategies
                              if 'End2End' not in str(s) and 'E2E' not in str(s)]
            if cal_strategies:
                strategy = cal_strategies[0]
                print(f"    使用校准策略: {strategy}")
            else:
                strategy = 'MSE_End2End'
                print(f"    [!] 无校准策略, 使用 E2E")

            df_cal_tp = df_tp[df_tp['Strategy'] == strategy].copy()
            if 'Fold' in df_cal_tp.columns:
                df_cal_tp_f1 = df_cal_tp[df_cal_tp['Fold'] == 1].copy()
            else:
                df_cal_tp_f1 = df_cal_tp
            df_cal_tp_f1['Model'] = df_cal_tp_f1['Model'].apply(clean_model_name)

            # 校准后: 全部数据
            df_cal_tp['Model'] = df_cal_tp['Model'].apply(clean_model_name)
            for name, grp in df_cal_tp.groupby('Model'):
                grp_all = grp[['True_Value', 'Pred_Value']].dropna()
                grp_f1 = df_cal_tp_f1[df_cal_tp_f1['Model'] == name]
                grp_f1 = grp_f1[['True_Value', 'Pred_Value']].dropna()
                preds_cal[name] = {
                    'all': grp_all,
                    'fold1': {
                        'y': grp_f1['True_Value'].values,
                        'y_pred': grp_f1['Pred_Value'].values
                    } if len(grp_f1) > 10 else None
                }


    # ==================== B. 计算指标 ====================
    def build_metrics(preds_dict, label):
        records = []
        for model, data in preds_dict.items():
            df = data['all']
            t_all = df['True_Value'].values
            p_all = df['Pred_Value'].values

            # 标准指标 (全部数据)
            std = compute_standard_metrics(t_all, p_all)

            # CPQ (Fold 1)
            if data['fold1'] is not None:
                cpq_info = compute_cpq_full(
                    data['fold1']['y'], data['fold1']['y_pred'])
            else:
                print(f"    [!] {model}: 无 Fold 1 数据, CPQ 使用全量")
                cpq_info = compute_cpq_full(t_all, p_all)

            cat = MODEL_CATEGORIES.get(model, 'Machine Learning')
            if model == 'Ours (G-PAT)':
                cat = 'Ours (G-PAT)'

            row = {'Model': model, 'Category': cat}
            row.update(std)
            row.update({
                'CPQ': cpq_info['CPQ'],
                'Dim_Ranking': cpq_info['Dim_Ranking'],
                'Dim_Width': cpq_info['Dim_Width'],
                'Dim_Skew': cpq_info['Dim_Skew'],
                'Dim_Tail': cpq_info['Dim_Tail'],
                'Dim_Overall': cpq_info['Dim_Overall'],
                'Skew_True': cpq_info['Skew_True'],
                'Skew_Pred': cpq_info['Skew_Pred'],
                'Skew_Ratio': cpq_info['Skew_Ratio'],
                'Skew_Concordance': cpq_info['Skew_Concordance'],
                'QSC_raw': cpq_info['QSC_raw'],
                'QSC_stw': cpq_info['QSC_stw'],
                'QSC_tail_stw': cpq_info['QSC_tail_stw'],
            })
            records.append(row)

        df_m = pd.DataFrame(records)
        df_m['Category'] = pd.Categorical(
            df_m['Category'], categories=CATEGORY_ORDER, ordered=True)
        df_m = df_m.sort_values(by=['Category', 'PCC']).reset_index(drop=True)
        return df_m

    print("\n  [*] 计算校准前指标...")
    df_metrics_e2e = build_metrics(preds_e2e, "E2E")

    print("\n  [*] 计算校准后指标...")
    df_metrics_cal = build_metrics(preds_cal, "Calibrated")

    # ==================== C. 构建预测数据 (用于 KDE 等) ====================
    def build_preds_df(preds_dict):
        rows = []
        for model, data in preds_dict.items():
            df = data['all'].copy()
            df['Model'] = model
            cat = MODEL_CATEGORIES.get(model, 'Machine Learning')
            if model == 'Ours (G-PAT)':
                cat = 'Ours (G-PAT)'
            df['Category'] = cat
            rows.append(df)
        # Ground Truth
        gt = preds_e2e.get('Ours (G-PAT)', preds_cal.get('Ours (G-PAT)'))
        if gt:
            gt_df = gt['all'][['True_Value']].copy()
            gt_df['Pred_Value'] = gt_df['True_Value']
            gt_df['Model'] = 'Ground Truth'
            gt_df['Category'] = 'Ground Truth'
            rows.append(gt_df)
        return pd.concat(rows, ignore_index=True)

    df_preds_e2e = build_preds_df(preds_e2e)
    df_preds_cal = build_preds_df(preds_cal)

    # ==================== D. 打印 & 保存 ====================
    for label, df_m in [("E2E (校准前)", df_metrics_e2e),
                         ("Calibrated (校准后)", df_metrics_cal)]:
        print(f"\n{'=' * 140}")
        print(f"  {label}")
        print(f"{'=' * 140}")
        print(f"{'#':<4} {'Model':<25} {'PCC':>6} {'CCC':>6} {'Width':>7} "
              f"{'Skew':>6} {'Tail':>6} {'Overall':>8} {'CPQ':>7}")
        print("-" * 140)
        for i, r in df_m.sort_values('CPQ', ascending=False).iterrows():
            marker = " <<<" if r['Model'] == 'Ours (G-PAT)' else ""
            print(f"{i+1:<4} {r['Model']:<25} {r['PCC']:>6.3f} {r['CCC']:>6.3f} "
                  f"{r['Dim_Width']:>7.4f} {r['Dim_Skew']:>6.3f} "
                  f"{r['Dim_Tail']:>6.4f} {r['Dim_Overall']:>8.4f} "
                  f"{r['CPQ']:>7.4f}{marker}")
        print("=" * 140)

    # 保存
    df_metrics_e2e.to_csv(os.path.join(SAVE_DIR, "Metrics_E2E.csv"),
                          index=False, float_format='%.6f')
    df_metrics_cal.to_csv(os.path.join(SAVE_DIR, "Metrics_Calibrated.csv"),
                          index=False, float_format='%.6f')
    print(f"\n  [+] 指标表已保存至 {SAVE_DIR}/")

    return df_metrics_e2e, df_metrics_cal, df_preds_e2e, df_preds_cal

# ================= Fig A: PCC + MSE (修改) =================
def plot_pcc_mse_dual(df_metrics, mode="E2E"):
    suffix = "E2E" if mode == "E2E" else "Cal"
    print(f"[*] 绘制 Fig A ({suffix}): PCC + MSE 双轴图...")

    fig, ax1 = plt.subplots(figsize=(14, 5.5))
    ax2 = ax1.twinx()

    start_idx = -0.5
    for cat in df_metrics['Category'].unique():
        count = len(df_metrics[df_metrics['Category'] == cat])
        ax1.axvspan(start_idx, start_idx + count,
                     color=CATEGORY_PALETTE.get(cat, '#FFF'), alpha=0.15, zorder=0)
        start_idx += count

    sns.barplot(data=df_metrics, x='Model', y='MSE', ax=ax1,
                color='#7F8C8D', alpha=0.6, zorder=2)
    max_mse = df_metrics['MSE'].max()
    ax1.set_ylim(0, max_mse * 1.35)
    ax1.set_ylabel("Mean Squared Error (MSE)", fontweight='bold',
                   color='#34495E', fontsize=22)

    # 【修改】数值标签: 两位小数, 不倾斜
    for i, row in df_metrics.iterrows():
        y_pos = row['MSE'] / 2 if row['MSE'] > (max_mse * 0.1) \
            else row['MSE'] + (max_mse * 0.02)
        va = 'center' if row['MSE'] > (max_mse * 0.1) else 'bottom'
        color = 'white' if row['MSE'] > (max_mse * 0.1) else '#34495E'
        ax1.text(i, y_pos, f"{row['MSE']:.0f}", ha='center', va=va,
                 fontsize=15, color=color, fontweight='bold', rotation=0)

    # 【删除】均值虚线

    sns.scatterplot(data=df_metrics, x='Model', y='PCC', hue='Category',
                    palette=CATEGORY_PALETTE, s=120, edgecolor='white',
                    zorder=5, ax=ax2, legend=False)
    ax2.plot(range(len(df_metrics)), df_metrics['PCC'],
             color='#2C3E50', alpha=0.7, linewidth=2.5, zorder=4)
    ax2.set_ylim(bottom=0.5, top=df_metrics['PCC'].max() + 0.1)
    ax2.set_ylabel("Predictive Accuracy (PCC)", fontweight='bold', fontsize=22)
    ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    # 【修改】PCC 标签: 两位小数, 不倾斜
    for i, row in df_metrics.iterrows():
        fw = 'bold' if row['Model'] == 'Ours (G-PAT)' else 'normal'
        fc = CATEGORY_PALETTE['Ours (G-PAT)'] if row['Model'] == 'Ours (G-PAT)' else 'black'
        ax2.text(i, row['PCC'] + 0.012, f"{row['PCC']:.2f}",
                 ha='center', va='bottom', fontsize=15, fontweight=fw,
                 color=fc, rotation=0)

    ax1.set_xticks(range(len(df_metrics)))
    ax1.set_xticklabels(df_metrics['Model'], rotation=40, ha='right', fontsize=18)
    for label in ax1.get_xticklabels():
        if 'Ours' in label.get_text():
            label.set_fontweight('bold')
            label.set_color(CATEGORY_PALETTE['Ours (G-PAT)'])
    ax1.set_xlabel("")
    ax1.set_xlim(-0.5, len(df_metrics) - 0.5)

    # 【修改】图例: 去掉 Average MSE
    legend_elements = [
        patches.Patch(facecolor='#7F8C8D', alpha=0.6, label='MSE'),
        Line2D([0], [0], color='#2C3E50', alpha=0.7, lw=2.5, marker='o',
               markersize=8, markerfacecolor='#888', label='PCC')
    ]
    ax1.legend(handles=legend_elements, loc='upper center',
               bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=True,
               fontsize=18, facecolor='white', edgecolor='#CCCCCC')
    sns.despine(right=False)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"Fig2A_PCC_MSE_{suffix}.pdf"), dpi=500)
    plt.close()


def plot_butterfly_var_recall(df_metrics, mode="E2E"):
    suffix = "E2E" if mode == "E2E" else "Cal"
    print(f"[*] 绘制 Fig B ({suffix}): VarRatio & Recall 蝴蝶图...")

    colors = [CATEGORY_PALETTE[cat] for cat in df_metrics['Category']]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 5.5), sharex=True,
                                    gridspec_kw={'hspace': 0.02})

    # ================= 上半部: VarRatio =================
    bars1 = ax1.bar(df_metrics['Model'], df_metrics['VarRatio'],
                    color=colors, edgecolor='none', alpha=0.9, width=0.7)

    max_var = df_metrics['VarRatio'].max()
    ax1.set_ylim(0.0, max(1.35, max_var * 1.15))

    # 【修改】Y 轴移到右边
    ax1.yaxis.tick_right()
    ax1.yaxis.set_label_position('right')
    ax1.set_ylabel("Variance Ratio", fontweight='bold', fontsize=22)
    # 【修改】Y 轴刻度间隔 0.2, 格式两位小数
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax1.tick_params(axis='y', labelsize=14, labelleft=False, labelright=True)
    # 【修改】修正: 隐藏的是 x 轴标签, 不是 y 轴
    ax1.tick_params(axis='x', labelbottom=False)
    # 【新增】显式设置 y 轴刻度字体大小, 与其他图统一
    for bar in bars1:
        if bar.get_height() > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"{bar.get_height():.2f}", ha='center', va='bottom',
                     fontsize=15, color='black', rotation=0)

    # ================= 下半部: Recall =================
    bars2 = ax2.bar(df_metrics['Model'], df_metrics['Recall'],
                    color=colors, edgecolor=colors, linewidth=1.5,
                    alpha=0.35, width=0.7)
    ax2.set_ylim(0.0, 57)
    ax2.invert_yaxis()
    ax2.set_ylabel("Top 5% Recall (%)", fontweight='bold', fontsize=22)
    ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter('%d'))
    ax2.set_yticks(np.arange(10, 55, 10))
    ax2.tick_params(axis='y', labelsize=14)

    for bar in bars2:
        if bar.get_height() > 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                     f"{bar.get_height():.0f}%", ha='center', va='center',
                     fontsize=15, color='black', rotation=0)

    # ================= X 轴 =================
    ax2.set_xticks(range(len(df_metrics)))
    ax2.set_xticklabels(df_metrics['Model'], rotation=40, ha='right', fontsize=18)
    for label in ax2.get_xticklabels():
        if 'Ours' in label.get_text():
            label.set_fontweight('bold')
            label.set_color(CATEGORY_PALETTE['Ours (G-PAT)'])

    ax1.spines['bottom'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax1.set_xlim(-0.5, len(df_metrics) - 0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"Fig2B_Butterfly_{suffix}.pdf"), dpi=500)
    plt.close()



# ================= Fig C: CPQ + CCC (修改) =================
def plot_cpq_ccc_bar(df_metrics, mode="E2E"):
    suffix = "E2E" if mode == "E2E" else "Cal"
    print(f"[*] 绘制 Fig C ({suffix}): CPQ + CCC 柱状折线图...")

    fig, ax1 = plt.subplots(figsize=(14, 6.5))
    ax2 = ax1.twinx()

    start_idx = -0.5
    for cat in df_metrics['Category'].unique():
        count = len(df_metrics[df_metrics['Category'] == cat])
        ax1.axvspan(start_idx, start_idx + count,
                     color=CATEGORY_PALETTE.get(cat, '#FFF'), alpha=0.15, zorder=0)
        start_idx += count

    sns.barplot(data=df_metrics, x='Model', y='CPQ', ax=ax1,
                color='#7F8C8D', alpha=0.6, zorder=2)
    max_cpq = df_metrics['CPQ'].max()
    ax1.set_ylim(0, max(1.15, max_cpq * 1.35))
    ax1.set_ylabel("Composite Prediction Quality (CPQ)",
                   fontweight='bold', color='#34495E', fontsize=22)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    # 【修改】CPQ 标签: 两位小数, 不倾斜
    for i, row in df_metrics.iterrows():
        y_pos = row['CPQ'] / 2 if row['CPQ'] > (max_cpq * 0.1) \
            else row['CPQ'] + (max_cpq * 0.02)
        va = 'center' if row['CPQ'] > (max_cpq * 0.1) else 'bottom'
        color = 'white' if row['CPQ'] > (max_cpq * 0.1) else '#34495E'
        ax1.text(i, y_pos, f"{row['CPQ']:.2f}", ha='center', va=va,
                 fontsize=15, color=color, fontweight='bold', rotation=0)

    # 【删除】Perfect CPQ 虚线

    # 【修改】CCC 散点: 采用与 Fig2A PCC 相同的类别配色
    sns.scatterplot(data=df_metrics, x='Model', y='CCC', hue='Category',
                    palette=CATEGORY_PALETTE, s=120, edgecolor='white',
                    zorder=5, ax=ax2, legend=False)
    ax2.plot(range(len(df_metrics)), df_metrics['CCC'],
             color='#2C3E50', alpha=0.7, linewidth=2.5, zorder=4)
    ax2.set_ylim(bottom=max(0.3, df_metrics['CCC'].min() - 0.1),
                 top=df_metrics['CCC'].max() + 0.1)
    ax2.set_ylabel("Concordance Correlation (CCC)",
                   fontweight='bold', fontsize=22)
    ax2.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    # 【修改】CCC 标签: 两位小数, 不倾斜
    for i, row in df_metrics.iterrows():
        fw = 'bold' if row['Model'] == 'Ours (G-PAT)' else 'normal'
        fc = CATEGORY_PALETTE['Ours (G-PAT)'] if row['Model'] == 'Ours (G-PAT)' else 'black'
        ax2.text(i, row['CCC'] + 0.008, f"{row['CCC']:.2f}",
                 ha='center', va='bottom', fontsize=15, fontweight=fw,
                 color=fc, rotation=0)

    ax1.set_xticks(range(len(df_metrics)))
    ax1.set_xticklabels(df_metrics['Model'], rotation=40, ha='right', fontsize=18)
    for label in ax1.get_xticklabels():
        if 'Ours' in label.get_text():
            label.set_fontweight('bold')
            label.set_color(CATEGORY_PALETTE['Ours (G-PAT)'])
    ax1.set_xlabel("")
    ax1.set_xlim(-0.5, len(df_metrics) - 0.5)

    # 【修改】图例: 去掉 Perfect CPQ, 与 Fig2A 风格统一
    legend_elements = [
        patches.Patch(facecolor='#7F8C8D', alpha=0.6, label='CPQ'),
        Line2D([0], [0], color='#2C3E50', alpha=0.7, lw=2.5, marker='o',
               markersize=8, markerfacecolor='#888', label='CCC')
    ]
    ax1.legend(handles=legend_elements, loc='upper center',
               bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=True,
               fontsize=18, facecolor='white', edgecolor='#CCCCCC')
    sns.despine(right=False)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, f"Fig2C_CPQ_CCC_{suffix}.pdf"), dpi=500)
    plt.close()



# ================= 5. 主函数 =================
if __name__ == "__main__":
    print("=" * 60)
    print("  Figure 2: 校准前 + 校准后 × 3 面板 = 6 张图")
    print("=" * 60)

    df_m_e2e, df_m_cal, df_p_e2e, df_p_cal = load_real_data()

    # ---- 校准前 (E2E) ----
    print("\n" + "=" * 60)
    print("  绘制校准前 (E2E) 图表...")
    print("=" * 60)
    plot_butterfly_var_recall(df_m_e2e, mode="E2E")
    plot_cpq_ccc_bar(df_m_e2e, mode="E2E")
    plot_pcc_mse_dual(df_m_e2e, mode="E2E")

    # ---- 校准后 (Calibrated) ----
    print("\n" + "=" * 60)
    print("  绘制校准后 (Calibrated) 图表...")
    print("=" * 60)
    plot_butterfly_var_recall(df_m_cal, mode="Cal")
    plot_cpq_ccc_bar(df_m_cal, mode="Cal")
    plot_pcc_mse_dual(df_m_cal, mode="Cal")

    print(f"\n[*] 全部完成! 6 张图已保存至 {SAVE_DIR}/")
    print("    校准前: Fig2A_PCC_MSE_E2E.pdf, Fig2B_Butterfly_E2E.pdf, Fig2C_CPQ_CCC_E2E.pdf")
    print("    校准后: Fig2A_PCC_MSE_Cal.pdf, Fig2B_Butterfly_Cal.pdf, Fig2C_CPQ_CCC_Cal.pdf")
    print("    数据表: Metrics_E2E.csv, Metrics_Calibrated.csv")
