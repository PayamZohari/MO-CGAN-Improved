import torch
import pandas as pd
import argparse  # <-- THE FIX IS HERE
from gtn_gat_model import EndToEndModel
from train import *
import snf


def find_new_biomarkers(cancer_type, model_path, top_n=200):
    print(f"\n--- Discovering new biomarkers for {cancer_type.upper()} using XAI ---")

    # --- Best Parameters (must match the saved model) ---
    best_params = {'lr': 0.001, 'alpha': 0.5, 'k': 20, 'gat_hid': 128, 'co_heads': 5, 'co_layers': 2}

    # 1. Load FULL dataset
    print("Loading full (unfiltered) dataset...")
    cna_df = pd.read_csv(f'data/{cancer_type}/cna_data.csv')
    met_df = pd.read_csv(f'data/{cancer_type}/met_data.csv')
    mrna_df = pd.read_csv(f'data/{cancer_type}/mrna_data.csv')
    rppa_df = pd.read_csv(f'data/{cancer_type}/rppa_data.csv')
    labels_df = pd.read_csv(f'data/{cancer_type}/subtype_data.csv')

    cna_data, met_data, mrna_data, rppa_data, labels = load_to_tensor(cna_df, met_df, mrna_df, rppa_df, labels_df)
    all_omics_tensors = [cna_data, met_data, mrna_data, rppa_data]

    # 2. Load the trained expert model
    print(f"Loading expert model from {model_path}")
    gcn_hidden_dim = 100
    num_classes = int(labels.max()) + 1
    model = EndToEndModel(num_edge_types=4, gat_in_features=gcn_hidden_dim,
                          gat_n_hid=int(best_params['gat_hid']),
                          n_class=num_classes, k=int(best_params['k']),
                          coattention_heads=int(best_params['co_heads']),
                          coattention_layers=int(best_params['co_layers']))
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # 3. Calculate feature importance using gradients
    mrna_data.requires_grad_(True)

    affinity = snf.compute.make_affinity([df.iloc[:, 1:].values for df in [cna_df, met_df, mrna_df, rppa_df]], K=20)
    adj = load_adj_to_tensor(affinity)

    gcn_models = [train_model('GCN', gcn_hidden_dim, d, a, labels)[0] for d, a in zip(all_omics_tensors, adj)]

    embeddings = [normalize(m.forward_1(d, a)) for m, d, a in zip(gcn_models, all_omics_tensors, adj)]
    embeddings[2] = normalize(gcn_models[2].forward_1(mrna_data, adj[2]))

    output = model(adj, embeddings)
    target_score = output.gather(1, labels.unsqueeze(1)).sum()
    target_score.backward()

    # 4. Rank features and save the new biomarker list
    feature_importance = mrna_data.grad.abs().sum(dim=0)
    feature_names = mrna_df.columns[1:]

    importance_df = pd.DataFrame({'gene': feature_names, 'importance': feature_importance.numpy()})
    importance_df = importance_df.sort_values(by='importance', ascending=False)

    new_biomarkers = importance_df.head(top_n)['gene'].tolist()

    print("\nTop 10 most important genes discovered by the model:")
    print(importance_df.head(10))

    output_path = f'data/{cancer_type}/model_discovered_biomarkers.txt'
    with open(output_path, 'w') as f:
        for gene in new_biomarkers:
            f.write(f"{gene}\n")

    print(f"\nSaved {top_n} model-discovered biomarkers to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cancer_type', '-t', type=str, default='brca')
    parser.add_argument('--model_path', '-p', type=str, required=True,
                        help="Path to the saved model weights trained on seed biomarkers")
    args = parser.parse_args()

    find_new_biomarkers(args.cancer_type, args.model_path)