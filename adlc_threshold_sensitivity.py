import os
import time
import copy
import numpy as np
import torch
import torch.nn.functional as F
import random
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from torch.nn import Linear, Sequential, ReLU
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, 
    recall_score, f1_score, average_precision_score
)
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
import warnings

warnings.filterwarnings("ignore")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def scaffold_split(dataset, train_ratio=0.8, val_ratio=0.1, seed=42):
    scaffolds = defaultdict(list)
    for i, data in enumerate(dataset):
        smiles = data.smiles
        if isinstance(smiles, list): smiles = smiles[0]
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            scaffold = f'__FAIL_{i}__'
        else:
            try:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                if scaffold == '':
                    scaffold = f'__FAIL_{i}__'
            except:
                scaffold = f'__FAIL_{i}__'
        scaffolds[scaffold].append(i)
        
    scaffold_sets = list(scaffolds.values())
    random.seed(seed)
    random.shuffle(scaffold_sets)
    
    train_cutoff = int(train_ratio * len(dataset))
    val_cutoff = int((train_ratio + val_ratio) * len(dataset))
    
    train_idx, val_idx, test_idx = [], [], []
    for scaffold_set in scaffold_sets:
        if len(train_idx) < train_cutoff:
            train_idx.extend(scaffold_set)
        elif len(train_idx) + len(val_idx) < val_cutoff:
            val_idx.extend(scaffold_set)
        else:
            test_idx.extend(scaffold_set)
            
    return train_idx, val_idx, test_idx

class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        data = self.dataset[idx].clone()
        data.train_idx = torch.tensor([idx], dtype=torch.long)
        return data

class GINEModel(torch.nn.Module):
    def __init__(self, in_channels, edge_dim, num_tasks):
        super().__init__()
        nn1 = Sequential(Linear(in_channels, 128), ReLU(), Linear(128, 128))
        nn2 = Sequential(Linear(128, 128), ReLU(), Linear(128, 128))
        nn3 = Sequential(Linear(128, 128), ReLU(), Linear(128, 128))
        
        self.conv1 = GINEConv(nn1, edge_dim=edge_dim)
        self.conv2 = GINEConv(nn2, edge_dim=edge_dim)
        self.conv3 = GINEConv(nn3, edge_dim=edge_dim)
        self.lin = Linear(128, num_tasks)
        self.proj = torch.nn.Sequential(Linear(128, 128), torch.nn.ReLU(), Linear(128, 64))

    def forward(self, data):
        x = data.x.float()
        edge_index = data.edge_index
        edge_attr = data.edge_attr.float()
        batch = data.batch
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = F.relu(self.conv3(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch)
        z = self.proj(x)
        logits = self.lin(x)
        return logits, z

def contrastive_loss(z1, z2, temperature=0.2):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    sim = torch.mm(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0)).to(z1.device)
    return F.cross_entropy(sim, labels)

@torch.no_grad()
def evaluate(model, loader):
    if len(loader) == 0:
        return {'roc_auc': 0.0, 'pr_auc': 0.0, 'acc': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        
    model.eval()
    y_true, y_scores = [], []
    for batch in loader:
        batch = batch.to(device)
        logits, _ = model(batch)
        y_true.append(batch.y.cpu())
        y_scores.append(logits.cpu())
        
    if len(y_true) == 0:
        return {'roc_auc': 0.0, 'pr_auc': 0.0, 'acc': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
        
    y_true = torch.cat(y_true, dim=0).numpy()
    y_scores = torch.cat(y_scores, dim=0).numpy()
    
    metrics_dict = {'roc_auc': [], 'pr_auc': [], 'acc': [], 'f1': [], 'precision': [], 'recall': []}
    for i in range(y_true.shape[1]):
        is_valid = y_true[:, i] == y_true[:, i]
        if np.sum(is_valid) > 0 and len(np.unique(y_true[is_valid, i])) > 1:
            y_v = y_true[is_valid, i]
            s_v = y_scores[is_valid, i]
            p_v = (s_v >= 0.0).astype(int)
            metrics_dict['roc_auc'].append(roc_auc_score(y_v, s_v))
            metrics_dict['pr_auc'].append(average_precision_score(y_v, s_v))
            metrics_dict['acc'].append(accuracy_score(y_v, p_v))
            metrics_dict['f1'].append(f1_score(y_v, p_v, zero_division=0))
            metrics_dict['precision'].append(precision_score(y_v, p_v, zero_division=0))
            metrics_dict['recall'].append(recall_score(y_v, p_v, zero_division=0))
                
    return {k: np.mean(v) if len(v) > 0 else 0.0 for k, v in metrics_dict.items()}

def run_threshold_evaluation(dataset_name, seeds=[42, 123, 2024, 3407, 9999], tau_list=[0.25, 0.50, 0.70, 0.85], lambda_weight=0.05, noise_std=0.01):
    print(f"\n" + "="*50)
    print(f"EVALUATING DATASET: {dataset_name} (SENSITIVITY ANALYSIS)")
    print("="*50)
    
    base_data_path = "data"
    dataset = MoleculeNet(root=f'{base_data_path}/{dataset_name.lower()}', name=dataset_name)
    num_tasks = dataset[0].y.shape[1]
    edge_dim = dataset[0].edge_attr.shape[1]
    
    criterion = torch.nn.BCEWithLogitsLoss()
    MAX_EPOCHS = 100
    PATIENCE = 10
    
    results = []
    
    for tau in tau_list:
        print(f"\n--- Testing Threshold tau = {tau} ---")
        for seed in seeds:
            set_seed(seed)
            train_idx, val_idx, test_idx = scaffold_split(dataset, train_ratio=0.8, val_ratio=0.1, seed=seed)
            
            train_dataset = dataset[train_idx]
            val_dataset = dataset[val_idx]
            test_dataset = dataset[test_idx]
            
            idx_train_dataset = IndexedDataset(train_dataset)
            train_loader = DataLoader(idx_train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32)
            test_loader = DataLoader(test_dataset, batch_size=32)
            seq_train_loader = DataLoader(idx_train_dataset, batch_size=32, shuffle=False)
            
            model_adlc = GINEModel(dataset.num_features, edge_dim, num_tasks).to(device)
            optim_adlc = torch.optim.Adam(model_adlc.parameters(), lr=1e-3)
            best_adlc_roc = 0.0
            best_adlc_state = None
            patience_counter = 0
            
            start_time = time.time()
            for epoch in range(1, MAX_EPOCHS + 1):
                model_adlc.train()
                for batch in train_loader:
                    batch = batch.to(device)
                    is_valid = batch.y == batch.y
                    optim_adlc.zero_grad()
                    logits, z = model_adlc(batch)
                    
                    prob = torch.sigmoid(logits.detach())
                    conf = torch.abs(prob - 0.5) * 2
                    conf_safe = torch.where(is_valid, conf, torch.ones_like(conf))
                    mol_conf = conf_safe.mean(dim=1)
                    
                    mask = mol_conf < tau
                    
                    if is_valid.sum() > 0:
                        cls_loss = criterion(logits[is_valid], batch.y[is_valid].float())
                    else:
                        cls_loss = 0.0
                    
                    if mask.sum() > 1:
                        aug_batch = copy.deepcopy(batch)
                        noise = torch.randn_like(aug_batch.x.float()) * noise_std
                        aug_batch.x = aug_batch.x.float() + noise
                        _, z_aug = model_adlc(aug_batch)
                        cont_loss = contrastive_loss(z[mask], z_aug[mask])
                    else:
                        cont_loss = 0.0
                        
                    loss = cls_loss + lambda_weight * cont_loss
                    if isinstance(loss, torch.Tensor):
                        loss.backward()
                        optim_adlc.step()
                        
                val_metrics = evaluate(model_adlc, val_loader)
                if val_metrics['roc_auc'] > best_adlc_roc:
                    best_adlc_roc = val_metrics['roc_auc']
                    best_adlc_state = copy.deepcopy(model_adlc.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= PATIENCE: break
            
            adlc_train_time = (time.time() - start_time) / 60.0
            
            if best_adlc_state is not None:
                model_adlc.load_state_dict(best_adlc_state)
            adlc_test_metrics = evaluate(model_adlc, test_loader)
            
            # Extract Low Conf info
            model_adlc.eval()
            train_confidences = torch.ones(len(train_dataset)).to(device)
            with torch.no_grad():
                for batch in seq_train_loader:
                    batch = batch.to(device)
                    logits, _ = model_adlc(batch)
                    prob = torch.sigmoid(logits)
                    conf = torch.abs(prob - 0.5) * 2
                    is_valid = batch.y == batch.y
                    conf_safe = torch.where(is_valid, conf, torch.ones_like(conf))
                    mol_conf = conf_safe.mean(dim=1)
                    train_confidences[batch.train_idx] = mol_conf
                    
            low_conf_count = (train_confidences < tau).sum().item()
            low_conf_ratio = (low_conf_count / len(train_dataset)) * 100
            
            print(f"[Seed {seed}] Threshold {tau} | ROC: {adlc_test_metrics['roc_auc']:.4f} | Low Conf Ratio: {low_conf_ratio:.2f}%")
            
            res_dict = {
                "Dataset": dataset_name,
                "Threshold": tau,
                "ROC_AUC": adlc_test_metrics['roc_auc'],
                "PR_AUC": adlc_test_metrics['pr_auc'],
                "F1": adlc_test_metrics['f1'],
                "Low_Conf_Ratio": round(low_conf_ratio, 2),
                "Selected_Molecules": low_conf_count,
                "Total_Train_Molecules": len(train_dataset),
                "Train_Time": round(adlc_train_time, 2)
            }
            results.append(res_dict)
            
    return results

def analyze_results(csv_path):
    df = pd.read_csv(csv_path)
    sns.set_theme(style="whitegrid", font_scale=1.2)
    
    # 1. Line Plot: ROC-AUC vs Threshold
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x='Threshold', y='ROC_AUC', hue='Dataset', marker='o', errorbar='sd')
    plt.title('ADLC-Mol Sensitivity: ROC-AUC vs Confidence Threshold', fontweight='bold')
    plt.ylabel('ROC-AUC Score')
    plt.xlabel('Confidence Threshold (τ)')
    plt.axvline(0.7, color='r', linestyle='--', label='Global Default (0.7)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('Threshold_Sensitivity_ROC.png', dpi=300)
    plt.close()
    
    # 2. Line Plot: Low Conf Ratio vs Threshold
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x='Threshold', y='Low_Conf_Ratio', hue='Dataset', marker='o', errorbar=None)
    plt.title('Molecule Selection Dynamics vs Threshold', fontweight='bold')
    plt.ylabel('Low Confidence Ratio (%)')
    plt.xlabel('Confidence Threshold (τ)')
    plt.axvline(0.7, color='r', linestyle='--', label='Global Default (0.7)')
    plt.legend()
    plt.tight_layout()
    plt.savefig('Threshold_Sensitivity_Ratio.png', dpi=300)
    plt.close()
    
    print("\n" + "="*60)
    print("ANALISIS SENSITIVITAS THRESHOLD ADLC-MOL")
    print("="*60)
    
    df_mean = df.groupby(['Dataset', 'Threshold']).mean().reset_index()
    for d in df['Dataset'].unique():
        sub = df_mean[df_mean['Dataset'] == d]
        best_tau = sub.loc[sub['ROC_AUC'].idxmax()]['Threshold']
        max_roc = sub['ROC_AUC'].max()
        
        # Amankan jika t=0.7 ada/tidak
        if 0.7 in sub['Threshold'].values:
            roc_07 = sub[sub['Threshold'] == 0.7]['ROC_AUC'].values[0]
        else:
            roc_07 = 0.0
            
        diff = max_roc - roc_07
        
        print(f"\nDataset: {d}")
        print(f"  - Threshold Optimal : {best_tau} (ROC: {max_roc:.4f})")
        print(f"  - Performa T=0.7    : {roc_07:.4f}")
        
        if diff < 0.01:
            print(f"  - Kesimpulan        : SANGAT ROBUST (T=0.7 sudah setara dengan optimal)")
        elif diff < 0.03:
            print(f"  - Kesimpulan        : MODERAT (T=0.7 masih kompetitif, adaptive threshold mungkin sedikit membantu)")
        else:
            print(f"  - Kesimpulan        : SENSITIF (Membutuhkan Adaptive Threshold di riset lanjutan)")
            
if __name__ == "__main__":
    datasets = ['BBBP', 'BACE', 'ClinTox', 'Tox21']
    tau_list = [0.25, 0.50, 0.70, 0.85]
    out_file = 'ADLC_Threshold_Sensitivity.csv'
    
    all_results = []
    
    if os.path.exists(out_file):
        df_exist = pd.read_csv(out_file)
        all_results = df_exist.to_dict('records')
        print(f"[INFO] File checkpoint ditemukan. Melanjutkan eksperimen...")
    
    for d in datasets:
        df_temp = pd.DataFrame(all_results)
        if not df_temp.empty and d in df_temp['Dataset'].values:
            completed_taus = df_temp[df_temp['Dataset'] == d]['Threshold'].unique()
            missing_taus = [t for t in tau_list if t not in completed_taus]
        else:
            missing_taus = tau_list
            
        if len(missing_taus) == 0:
            print(f"[INFO] Melewati {d}, semua threshold telah diuji.")
            continue
            
        res = run_threshold_evaluation(d, seeds=[42, 123, 2024, 3407, 9999], tau_list=missing_taus)
        all_results.extend(res)
        
        pd.DataFrame(all_results).to_csv(out_file, index=False)
        print(f"[INFO] Berhasil menyimpan hasil {d} ke {out_file}")
        
    if len(all_results) > 0:
        analyze_results(out_file)
