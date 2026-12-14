"""Evaluation metrics used in the reference notebook."""
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
def compute_metrics(gpre, delta_true, delta_pred):
    gpost_true = gpre + delta_true
    gpost_pred = gpre + delta_pred

    n_samples = len(delta_true)
    all_pcc, top50_pcc, top20_pcc, recalls, directions, gpost_pcc_list = [], [], [], [], [], []

    for i in range(n_samples):
        t_val = delta_true[i]
        p_val = delta_pred[i]

        r_all, _ = pearsonr(t_val, p_val)
        all_pcc.append(0.0 if np.isnan(r_all) else r_all)

        rg, _ = pearsonr(gpost_true[i], gpost_pred[i])
        if not np.isnan(rg): gpost_pcc_list.append(rg)

        abs_t = np.abs(t_val)
        top50_true_idx = np.argsort(abs_t)[-50:]
        top20_true_idx = np.argsort(abs_t)[-20:]

        r_50, _ = pearsonr(t_val[top50_true_idx], p_val[top50_true_idx])
        top50_pcc.append(0.0 if np.isnan(r_50) else r_50)

        r_20, _ = pearsonr(t_val[top20_true_idx], p_val[top20_true_idx])
        top20_pcc.append(0.0 if np.isnan(r_20) else r_20)

        top50_pred_idx = np.argsort(np.abs(p_val))[-50:]
        intersection = len(set(top50_true_idx).intersection(set(top50_pred_idx)))
        recalls.append(intersection / 50.0)

        same_dir = np.sum(np.sign(t_val[top50_true_idx]) == np.sign(p_val[top50_true_idx]))
        directions.append(same_dir / 50.0)

    delta_mse = mean_squared_error(delta_true, delta_pred)
    gpost_mse = mean_squared_error(gpost_true, gpost_pred)
    rmse = np.sqrt(delta_mse)

    return {
        "All_Δ_PCC": float(np.mean(all_pcc)),
        "Top50_Δ_PCC": float(np.mean(top50_pcc)),
        "Top20_Δ_PCC": float(np.mean(top20_pcc)),
        "Recall@50": float(np.mean(recalls)),
        "Direction@50": float(np.mean(directions)),
        "Δ_MSE": float(delta_mse),
        "Δ_RMSE": float(rmse),
        "Gpost_MSE": float(gpost_mse),
        "Gpost_PCC": float(np.nanmean(gpost_pcc_list))
    }
