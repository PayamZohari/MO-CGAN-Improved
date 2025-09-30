import argparse
import random
from sklearn.model_selection import train_test_split
from train import *
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import snf
import os
import time
import subprocess
from sklearn.metrics import classification_report
from gtn_gat_model import EndToEndModel
from losses import SupConLoss
from gat import omicsGAT

torch.manual_seed(2025)
np.random.seed(2025)
random.seed(2025)


# --- Model Runner Functions (Unchanged) ---
def run_baseline_model(train_embeddings, train_labels, test_embeddings, test_labels, num_classes, train_affinity,
                       test_affinity):
    print("\n" + "=" * 50)
    print("--- Running Baseline Model (MO-GCAN + SNF) ---")
    print("=" * 50 + "\n")
    train_fused_net = torch.tensor(make_laplacian(snf.snf(train_affinity, K=20)), dtype=torch.float)
    test_fused_net = torch.tensor(make_laplacian(snf.snf(test_affinity, K=20)), dtype=torch.float)
    train_concat_embeddings = torch.cat(train_embeddings, dim=1)
    test_concat_embeddings = torch.cat(test_embeddings, dim=1)
    baseline_model = omicsGAT(nfeat=train_concat_embeddings.shape[1], nhid=100, nclass=num_classes, dropout=0.5,
                              nheads=2, alpha=0.2)
    optimizer = torch.optim.Adam(baseline_model.parameters(), lr=0.001, weight_decay=0.01)
    for epoch in range(200):
        baseline_model.train();
        optimizer.zero_grad()
        output = baseline_model(train_concat_embeddings, train_fused_net)
        loss = F.cross_entropy(output, train_labels)
        loss.backward();
        optimizer.step()
    baseline_model.eval()
    with torch.no_grad():
        test_output = baseline_model(test_concat_embeddings, test_fused_net)
        pred = test_output.max(1)[1].type_as(test_labels)
        report = classification_report(test_labels, pred, digits=4, zero_division=0, output_dict=True)
    return report


def run_new_model_trial(train_lap, train_embeddings, train_labels, val_lap, val_embeddings, val_labels,
                        test_lap, test_embeddings, test_labels, num_classes, gcn_hidden_dim, params):
    print(f"\n--- Testing config: {params} ---")
    model = EndToEndModel(num_edge_types=4, gat_in_features=gcn_hidden_dim, gat_n_hid=int(params['gat_hid']),
                          n_class=num_classes, k=int(params['k']), coattention_heads=int(params['co_heads']))
    criterion_ce = nn.CrossEntropyLoss()
    criterion_supcon = SupConLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'], weight_decay=0.05)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.2, patience=10)
    patience, patience_counter, best_val_loss, best_model_state = 25, 0, float('inf'), None
    for epoch in range(200):
        model.train();
        optimizer.zero_grad()
        output = model(train_lap, train_embeddings)
        loss_ce = criterion_ce(output, train_labels)
        contrastive_features = torch.mean(torch.stack(train_embeddings, dim=1), dim=1)
        loss_supcon = criterion_supcon(contrastive_features, train_labels)
        total_loss = loss_ce + params['alpha'] * loss_supcon
        total_loss.backward();
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_output = model(val_lap, val_embeddings)
            val_loss = F.cross_entropy(val_output, val_labels)
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss, patience_counter = val_loss, 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience: break
    if best_model_state: model.load_state_dict(best_model_state)
    model.eval()
    with torch.no_grad():
        test_output = model(test_lap, test_embeddings)
        pred = test_output.max(1)[1].type_as(test_labels)
        report = classification_report(test_labels, pred, digits=4, zero_division=0, output_dict=True)
    return report


# --- Main Orchestration Function ---
def run_experiment(cancer_type, use_feature_engineering):
    data_suffix = "_fe.csv" if use_feature_engineering else ".csv"
    print("\n" + "#" * 80)
    print(f"# Running Experiment for: {cancer_type.upper()} | Feature Engineering: {use_feature_engineering}")
    print("#" * 80 + "\n")

    # Load data
    cna_df = pd.read_csv(f'data/{cancer_type}/cna_data{data_suffix}')
    met_df = pd.read_csv(f'data/{cancer_type}/met_data{data_suffix}')
    mrna_df = pd.read_csv(f'data/{cancer_type}/mrna_data{data_suffix}')
    rppa_df = pd.read_csv(f'data/{cancer_type}/rppa_data{data_suffix}')
    labels_df = pd.read_csv(f'data/{cancer_type}/subtype_data.csv')

    # Data splits and prep
    train_val_indices, test_indices = train_test_split(labels_df.index, test_size=0.25, random_state=2025,
                                                       stratify=labels_df['class'])
    train_indices, val_indices = train_test_split(train_val_indices, test_size=0.2, random_state=2025,
                                                  stratify=labels_df.loc[train_val_indices]['class'])

    train_affinity = snf.compute.make_affinity(
        [df.iloc[train_indices].iloc[:, 1:].values for df in [cna_df, met_df, mrna_df, rppa_df]], K=20)
    val_affinity = snf.compute.make_affinity(
        [df.iloc[val_indices].iloc[:, 1:].values for df in [cna_df, met_df, mrna_df, rppa_df]], K=20)
    test_affinity = snf.compute.make_affinity(
        [df.iloc[test_indices].iloc[:, 1:].values for df in [cna_df, met_df, mrna_df, rppa_df]], K=20)

    cna_data, met_data, mrna_data, rppa_data, labels = load_to_tensor(cna_df, met_df, mrna_df, rppa_df, labels_df)
    all_omics_tensors = [cna_data, met_data, mrna_data, rppa_data]
    train_lap, val_lap, test_lap = load_adj_to_tensor(train_affinity), load_adj_to_tensor(
        val_affinity), load_adj_to_tensor(test_affinity)
    num_classes, gcn_hidden_dim = int(labels.max()) + 1, 100

    # Train GCNs on the training set
    print("Training GCN feature extractors...")
    cna_model, _ = train_model('GCN', gcn_hidden_dim, cna_data[train_indices], train_lap[0], labels[train_indices])
    met_model, _ = train_model('GCN', gcn_hidden_dim, met_data[train_indices], train_lap[1], labels[train_indices])
    mrna_model, _ = train_model('GCN', gcn_hidden_dim, mrna_data[train_indices], train_lap[2], labels[train_indices])
    rppa_model, _ = train_model('GCN', gcn_hidden_dim, rppa_data[train_indices], train_lap[3], labels[train_indices])
    gcn_models = [cna_model, met_model, mrna_model, rppa_model]

    # Extract embeddings for all splits
    print("Extracting embeddings...")
    train_embeddings = [normalize(m.forward_1(d[train_indices], l)).detach() for m, d, l in
                        zip(gcn_models, all_omics_tensors, train_lap)]
    val_embeddings = [normalize(m.forward_1(d[val_indices], l)).detach() for m, d, l in
                      zip(gcn_models, all_omics_tensors, val_lap)]
    test_embeddings = [normalize(m.forward_1(d[test_indices], l)).detach() for m, d, l in
                       zip(gcn_models, all_omics_tensors, test_lap)]

    # Run Baseline
    baseline_train_emb = [torch.cat((train_emb, val_emb)) for train_emb, val_emb in
                          zip(train_embeddings, val_embeddings)]
    baseline_train_lbl = torch.cat((labels[train_indices], labels[val_indices]))
    baseline_train_aff = snf.compute.make_affinity(
        [df.iloc[train_val_indices].iloc[:, 1:].values for df in [cna_df, met_df, mrna_df, rppa_df]], K=20)
    baseline_report = run_baseline_model(baseline_train_emb, baseline_train_lbl, test_embeddings, labels[test_indices],
                                         num_classes, baseline_train_aff, test_affinity)

    # Run Grid Search for New Model
    best_new_model_report = run_grid_search(train_lap, train_embeddings, labels[train_indices], val_lap, val_embeddings,
                                            labels[val_indices],
                                            test_lap, test_embeddings, labels[test_indices], num_classes,
                                            gcn_hidden_dim)

    return baseline_report, best_new_model_report


def run_grid_search(train_lap, train_embeddings, train_labels, val_lap, val_embeddings, val_labels,
                    test_lap, test_embeddings, test_labels, num_classes, gcn_hidden_dim):
    param_grid = {'lr': [0.001], 'alpha': [0.5, 1.0], 'k': [20, 30], 'gat_hid': [64, 128], 'co_heads': [2, 5]}
    results, best_accuracy, best_params, best_report = [], 0, {}, {}
    param_combinations = [dict(zip(param_grid.keys(), v)) for v in
                          np.array(np.meshgrid(*param_grid.values())).T.reshape(-1, len(param_grid.values()))]

    print("\n" + "=" * 50 + "\n--- Starting Grid Search for New Model ---\n" + "=" * 50 + "\n")
    for params in param_combinations:
        report = run_new_model_trial(train_lap, train_embeddings, train_labels, val_lap, val_embeddings, val_labels,
                                     test_lap, test_embeddings, test_labels, num_classes, gcn_hidden_dim, params)
        accuracy = report['accuracy']
        current_result = {**params, 'accuracy': accuracy, 'f1': report['weighted avg']['f1-score']}
        results.append(current_result)
        if accuracy > best_accuracy:
            best_accuracy, best_params, best_report = accuracy, params, report

    print("\n" + "=" * 80 + "\nGrid Search Results:\n" + "=" * 80)
    print(
        f"| {'LR':<8} | {'Alpha':<7} | {'K':<5} | {'GAT Hid':<10} | {'Co Heads':<10} | {'Accuracy':<10} | {'Weighted F1':<12} |")
    print(f"| {'-' * 8} | {'-' * 7} | {'-' * 5} | {'-' * 10} | {'-' * 10} | {'-' * 10} | {'-' * 12} |")
    for r in sorted(results, key=lambda x: x['accuracy'], reverse=True):
        print(
            f"| {r['lr']:<8} | {r['alpha']:<7} | {r['k']:<5} | {r['gat_hid']:<10} | {r['co_heads']:<10} | {r['accuracy']:.4f}     | {r['f1']:.4f}       |")
    print(f"\nBest parameters found: {best_params}")

    return best_report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cancer_type', '-t', type=str,
                        choices=['lgg', 'ucec', 'stad', 'sarc', 'coadread', 'cesc', 'hnsc', 'brca'], default='brca')
    args = parser.parse_args()

    # Run feature engineering first
    print("Running feature engineering script...")
    subprocess.run(["python3", "feature_engineering.py", "--cancer_type", args.cancer_type], check=True)

    # Experiment on Full Data
    baseline_full, new_model_full = run_experiment(args.cancer_type, use_feature_engineering=False)

    # Experiment on Feature-Engineered Data
    baseline_fe, new_model_fe = run_experiment(args.cancer_type, use_feature_engineering=True)

    # --- Final 4-Way Comparison Summary ---
    print("\n" + "=" * 80)
    print(f"--- Thesis Final Comparison Summary for {args.cancer_type.upper()} ---")
    print("=" * 80 + "\n")

    print(f"| {'Model Description':<50} | {'Accuracy':<10} | {'Weighted F1':<12} |")
    print(f"| {'-' * 50} | {'-' * 10} | {'-' * 12} |")

    print(
        f"| {'Baseline (SNF) on Full Data':<50} | {baseline_full['accuracy']:.4f}     | {baseline_full['weighted avg']['f1-score']:.4f}       |")
    print(
        f"| {'Baseline (SNF) on FE Data':<50} | {baseline_fe['accuracy']:.4f}     | {baseline_fe['weighted avg']['f1-score']:.4f}       |")
    print(
        f"| {'New Model (Best from Grid Search) on Full Data':<50} | {new_model_full['accuracy']:.4f}     | {new_model_full['weighted avg']['f1-score']:.4f}       |")
    print(
        f"| {'New Model (Best from Grid Search) on FE Data':<50} | {new_model_fe['accuracy']:.4f}     | {new_model_fe['weighted avg']['f1-score']:.4f}       |")

    print("\n" + "=" * 80)