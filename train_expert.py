import argparse
from sklearn.model_selection import train_test_split
from train import *
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from gtn_gat_model import EndToEndModel
from losses import SupConLoss
import snf


def train_expert_model(cancer_type='brca'):
    # --- Best Parameters Found from Grid Search ---
    best_params = {'lr': 0.001, 'alpha': 0.5, 'k': 20, 'gat_hid': 128, 'co_heads': 5, 'co_layers': 2}

    # --- Data Loading (Full, Unfiltered Data) ---
    print("Loading FULL (unfiltered) data...")
    cna_df = pd.read_csv(f'data/{cancer_type}/cna_data.csv', header=0, index_col=None)
    met_df = pd.read_csv(f'data/{cancer_type}/met_data.csv', header=0, index_col=None)
    mrna_df = pd.read_csv(f'data/{cancer_type}/mrna_data.csv', header=0, index_col=None)
    rppa_df = pd.read_csv(f'data/{cancer_type}/rppa_data.csv', header=0, index_col=None)
    labels_df = pd.read_csv(f'data/{cancer_type}/subtype_data.csv', header=0, index_col=None)

    train_val_indices, _ = train_test_split(labels_df.index, test_size=0.25, random_state=2025,
                                            stratify=labels_df['class'])
    train_indices, val_indices = train_test_split(train_val_indices, test_size=0.2, random_state=2025,
                                                  stratify=labels_df.loc[train_val_indices]['class'])

    train_affinity = snf.compute.make_affinity(
        [df.iloc[train_indices].iloc[:, 1:].values for df in [cna_df, met_df, mrna_df, rppa_df]], K=20)
    val_affinity = snf.compute.make_affinity(
        [df.iloc[val_indices].iloc[:, 1:].values for df in [cna_df, met_df, mrna_df, rppa_df]], K=20)
    cna_data, met_data, mrna_data, rppa_data, labels = load_to_tensor(cna_df, met_df, mrna_df, rppa_df, labels_df)
    train_lap, val_lap = load_adj_to_tensor(train_affinity), load_adj_to_tensor(val_affinity)
    gcn_hidden_dim, num_classes = 100, int(labels.max()) + 1

    models = [train_model('GCN', gcn_hidden_dim, d[train_indices], l, labels[train_indices])[0] for d, l in
              zip([cna_data, met_data, mrna_data, rppa_data], train_lap)]

    train_embeddings = [normalize(m.forward_1(d[train_indices], l)).detach() for m, d, l in
                        zip(models, [cna_data, met_data, mrna_data, rppa_data], train_lap)]
    val_embeddings = [normalize(m.forward_1(d[val_indices], l)).detach() for m, d, l in
                      zip(models, [cna_data, met_data, mrna_data, rppa_data], val_lap)]

    # --- Final Model Training ---
    model = EndToEndModel(num_edge_types=4, gat_in_features=gcn_hidden_dim,
                          gat_n_hid=int(best_params['gat_hid']),
                          n_class=num_classes, k=int(best_params['k']),
                          coattention_heads=int(best_params['co_heads']),
                          coattention_layers=int(best_params['co_layers']))

    optimizer = torch.optim.Adam(model.parameters(), lr=best_params['lr'], weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
    criterion_ce, criterion_supcon = nn.CrossEntropyLoss(), SupConLoss()
    best_val_loss, patience_counter = float('inf'), 0

    print("Training expert model on full data with best parameters...")
    for epoch in range(200):
        model.train()
        optimizer.zero_grad()
        output = model(train_lap, train_embeddings)
        loss_ce = criterion_ce(output, labels[train_indices])
        contrastive_features = torch.mean(torch.stack(train_embeddings, dim=1), dim=1)
        loss_supcon = criterion_supcon(contrastive_features, labels[train_indices])
        total_loss = loss_ce + best_params['alpha'] * loss_supcon
        total_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_output = model(val_lap, val_embeddings)
            val_loss = F.cross_entropy(val_output, labels[val_indices])

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= 20:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # --- Save Model ---
    save_path = f"result/{cancer_type}/expert_model_full_data.pth"
    torch.save(best_model_state, save_path)
    print(f"Expert model trained and saved to {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cancer_type', '-t', type=str, default='brca')
    args = parser.parse_args()
    train_expert_model(args.cancer_type)