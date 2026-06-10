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
            # FIX: Jangan gabungkan molekul yang gagal parsing ke dalam 1 scaffold raksasa!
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
    # FIX: Anti-crash safeguard untuk split yang kosong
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

def run_dataset_evaluation(dataset_name, seeds=[42, 123, 2024, 3407, 9999], conf_threshold=0.7, lambda_weight=0.05, noise_std=0.01):
    print(f"\n" + "="*50)
    print(f"EVALUATING DATASET: {dataset_name}")
    print("="*50)
    
    base_data_path = "data"
    dataset = MoleculeNet(root=f'{base_data_path}/{dataset_name.lower()}', name=dataset_name)
    num_tasks = dataset[0].y.shape[1]
    edge_dim = dataset[0].edge_attr.shape[1]
    
    seed_results = []
    criterion = torch.nn.BCEWithLogitsLoss()
    MAX_EPOCHS = 100
    PATIENCE = 10
    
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
        
        # =====================================================================
        # STAGE 1: Train Baseline Model
        # =====================================================================
        model_base = GINEModel(dataset.num_features, edge_dim, num_tasks).to(device)
        optim_base = torch.optim.Adam(model_base.parameters(), lr=1e-3)
        best_base_roc = 0.0
        best_base_state = None
        patience_counter = 0
        
        start_time = time.time()
        for epoch in range(1, MAX_EPOCHS + 1):
            model_base.train()
            for batch in train_loader:
                batch = batch.to(device)
                is_valid = batch.y == batch.y
                optim_base.zero_grad()
                logits, _ = model_base(batch)
                if is_valid.sum() > 0:
                    loss = criterion(logits[is_valid], batch.y[is_valid].float())
                    loss.backward()
                    optim_base.step()
            val_metrics = evaluate(model_base, val_loader)
            if val_metrics['roc_auc'] > best_base_roc:
                best_base_roc = val_metrics['roc_auc']
                best_base_state = copy.deepcopy(model_base.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE: break
        base_train_time = (time.time() - start_time) / 60.0
        
        if best_base_state is not None:
            model_base.load_state_dict(best_base_state)
        base_test_metrics = evaluate(model_base, test_loader)
        
        # =====================================================================
        # STAGE 2: Train GINE + Contrastive (ALL SAMPLES)
        # =====================================================================
        model_all = GINEModel(dataset.num_features, edge_dim, num_tasks).to(device)
        optim_all = torch.optim.Adam(model_all.parameters(), lr=1e-3)
        best_all_roc = 0.0
        best_all_state = None
        patience_counter = 0
        
        start_time = time.time()
        for epoch in range(1, MAX_EPOCHS + 1):
            model_all.train()
            for batch in train_loader:
                batch = batch.to(device)
                is_valid = batch.y == batch.y
                optim_all.zero_grad()
                logits, z = model_all(batch)
                if is_valid.sum() > 0:
                    cls_loss = criterion(logits[is_valid], batch.y[is_valid].float())
                else:
                    cls_loss = 0.0
                
                aug_batch = copy.deepcopy(batch)
                noise = torch.randn_like(aug_batch.x.float()) * noise_std
                aug_batch.x = aug_batch.x.float() + noise
                _, z_aug = model_all(aug_batch)
                cont_loss = contrastive_loss(z, z_aug)
                
                loss = cls_loss + lambda_weight * cont_loss
                if isinstance(loss, torch.Tensor):
                    loss.backward()
                    optim_all.step()
            val_metrics = evaluate(model_all, val_loader)
            if val_metrics['roc_auc'] > best_all_roc:
                best_all_roc = val_metrics['roc_auc']
                best_all_state = copy.deepcopy(model_all.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE: break
        all_train_time = (time.time() - start_time) / 60.0
        
        if best_all_state is not None:
            model_all.load_state_dict(best_all_state)
        all_test_metrics = evaluate(model_all, test_loader)
        
        # =====================================================================
        # STAGE 3: Train ADLC-Mol (Dynamic Curriculum Confidence)
        # =====================================================================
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
                
                # Dynamic Curriculum Confidence!
                prob = torch.sigmoid(logits.detach())
                conf = torch.abs(prob - 0.5) * 2
                conf_safe = torch.where(is_valid, conf, torch.ones_like(conf))
                mol_conf = conf_safe.mean(dim=1)
                
                mask = mol_conf < conf_threshold
                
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
        
        # Ekstraksi metrik akhir Low-Confidence setelah model terlatih sempurna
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
                
        low_conf_count = (train_confidences < conf_threshold).sum().item()
        low_conf_ratio = (low_conf_count / len(train_dataset)) * 100
        avg_confidence = train_confidences.mean().item()
        
        print(f"[Seed {seed}] Base: {base_test_metrics['roc_auc']:.4f} | Cont-All: {all_test_metrics['roc_auc']:.4f} | ADLC: {adlc_test_metrics['roc_auc']:.4f}")
        
        model_results = [
            ("Baseline", base_test_metrics, base_train_time),
            ("Contrastive-All", all_test_metrics, all_train_time),
            ("ADLC-Mol", adlc_test_metrics, adlc_train_time)
        ]
        
        for model_name, metrics, t_time in model_results:
            res_dict = {"Dataset": dataset_name, "Seed": seed, "Model": model_name}
            res_dict.update(metrics)
            res_dict["Train_Time(min)"] = round(t_time, 2)
            if model_name == "ADLC-Mol":
                res_dict["Low_Conf_Ratio(%)"] = round(low_conf_ratio, 2)
                res_dict["Mean_Confidence"] = round(avg_confidence, 4)
                res_dict["Selected_Molecules"] = low_conf_count
                res_dict["Total_Train_Molecules"] = len(train_dataset)
            seed_results.append(res_dict)

    return seed_results

def plot_metrics(df_summary, df_raw):
    sns.set_theme(style="whitegrid")
    
    plt.figure(figsize=(16, 7))
    ax1 = sns.barplot(data=df_raw, x='Dataset', y='roc_auc', hue='Model', capsize=.1, errorbar='sd', palette=['#95a5a6', '#f39c12', '#e74c3c'])
    plt.title('Performance Validation: ROC-AUC Across MoleculeNet Datasets', fontsize=16, fontweight='bold')
    plt.ylim(0.5, 1.0)
    plt.ylabel('ROC-AUC Score', fontsize=12)
    plt.xlabel('Dataset (Scaffold Split)', fontsize=12)
    plt.legend(title='Architecture', loc='upper right')
    plt.tight_layout()
    plt.savefig('ROC_AUC_Benchmark.png', dpi=300)

if __name__ == "__main__":
    datasets_to_test = ['BBBP', 'BACE', 'ClinTox', 'HIV', 'MUV', 'SIDER', 'Tox21', 'ToxCast']
    
    raw_csv_path = 'ADLC_Benchmark_Raw.csv'
    
    # ==========================================
    # SISTEM CHECKPOINT: Lanjutkan jika ada error
    # ==========================================
    if os.path.exists(raw_csv_path):
        df_raw = pd.read_csv(raw_csv_path)
        all_raw_results = df_raw.to_dict('records')
        processed_datasets = df_raw['Dataset'].unique().tolist()
        print(f"\n[INFO] Ditemukan file checkpoint '{raw_csv_path}'.")
        print(f"[INFO] Dataset yang sudah selesai: {processed_datasets}")
    else:
        all_raw_results = []
        processed_datasets = []
        
    for d_name in datasets_to_test:
        if d_name in processed_datasets:
            print(f"\n[INFO] Melewati {d_name} karena sudah diselesaikan pada run sebelumnya.")
            continue
            
        res = run_dataset_evaluation(d_name)
        all_raw_results.extend(res)
        
        # Simpan langsung ke CSV setiap kali 1 dataset selesai!
        df_temp = pd.DataFrame(all_raw_results)
        df_temp.to_csv(raw_csv_path, index=False)
        print(f"[INFO] Berhasil menyimpan hasil {d_name} ke {raw_csv_path}!")
        
    # ==========================================
    # GENERATE SUMMARY & PLOTS
    # ==========================================
    if len(all_raw_results) > 0:
        df_raw = pd.DataFrame(all_raw_results)
        
        df_summary = df_raw.groupby(['Dataset', 'Model']).agg({
            'roc_auc': ['mean', 'std'],
            'pr_auc': ['mean', 'std']
        }).reset_index()
        
        formatted_data = []
        for d in datasets_to_test:
            if d not in df_raw['Dataset'].values:
                continue
                
            row = {'Dataset': d}
            for m in ['Baseline', 'Contrastive-All', 'ADLC-Mol']:
                subset = df_summary[(df_summary['Dataset'] == d) & (df_summary['Model'] == m)]
                if not subset.empty:
                    roc_mean = subset['roc_auc']['mean'].values[0]
                    roc_std = subset['roc_auc']['std'].values[0]
                    row[f'{m}_ROC'] = f"{roc_mean:.4f} ± {roc_std:.4f}"
                    
                    if m == 'ADLC-Mol':
                        base_roc_mean = df_summary[(df_summary['Dataset'] == d) & (df_summary['Model'] == 'Baseline')]['roc_auc']['mean'].values[0]
                        row['Delta_vs_Base'] = f"{(roc_mean - base_roc_mean):+.4f}"
            formatted_data.append(row)
            
        df_final = pd.DataFrame(formatted_data)
        
        print("\n\n" + "="*110)
        print("FINAL MULTI-DATASET BENCHMARK REPORT (ROC-AUC)")
        print("="*110)
        print(df_final.to_string(index=False))
        
        df_final.to_csv('ADLC_Benchmark_Summary.csv', index=False)
        
        try:
            plot_metrics(df_summary, df_raw)
            print("[INFO] Grafik evaluasi berhasil disimpan!")
        except Exception as e:
            print(f"[WARNING] Gagal membuat grafik: {e}")
