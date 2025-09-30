import pandas as pd
import os
import shutil


def filter_dataframe(df, gene_list, omic_name):
    print(f"\n--- Filtering {omic_name} Data ---")
    print(f"Original shape: {df.shape}")
    patient_id_col = df.columns[0]
    available_biomarkers = [gene for gene in gene_list if gene in df.columns]

    # --- ROBUSTNESS CHECK ---
    if not available_biomarkers:
        print(f"Warning: No matching biomarkers found for {omic_name}. Using the original full dataset.")
        print(f"New shape:      {df.shape}")
        return df  # Return the original dataframe
    # --- END CHECK ---

    columns_to_keep = [patient_id_col] + available_biomarkers
    df_filtered = df[columns_to_keep]
    print(f"Kept {len(available_biomarkers)} of {len(gene_list)} biomarkers found.")
    print(f"New shape:      {df_filtered.shape}")
    return df_filtered


# ... (The rest of the file, including filter_methylation_dataframe and the main function, can remain the same)
def filter_methylation_dataframe(df, gene_list):
    print("\n--- Filtering Methylation Data ---")
    print(f"Original shape: {df.shape}")
    patient_id_col = df.columns[0]
    gene_pattern = '|'.join(gene_list)
    filtered_cols = df.columns[df.columns.str.contains(gene_pattern, case=False, na=False)]

    if filtered_cols.empty:
        print(f"Warning: No matching methylation biomarkers found. Using the original full dataset.")
        print(f"New shape:      {df.shape}")
        return df

    columns_to_keep = [patient_id_col] + filtered_cols.tolist()
    df_filtered = df[columns_to_keep]
    print(f"Found and kept {len(filtered_cols)} CpG sites related to {len(gene_list)} biomarker genes.")
    print(f"New shape:      {df_filtered.shape}")
    return df_filtered


def apply_brca_feature_engineering():
    cancer_type = 'brca'
    print(f"--- Starting Feature Engineering for {cancer_type.upper()} ---")
    data_dir = os.path.join('data', cancer_type)

    pam50_genes = ['FOXC1', 'SFRP1', 'MIA', 'ESR1', 'PGR', 'ERBB2', 'GRB7', 'MKI67', 'AURKA', 'MYC', 'EGFR', 'FGFR4',
                   'FOXM1', 'BLVRA', 'CXXC5', 'GPR160', 'TMEM45B', 'CCNE1', 'CDC20', 'NUF2', 'CEP55', 'CDC6', 'KIF2C',
                   'ACTR3B', 'PHGDH', 'CDH3', 'NAT1', 'SLC39A6', 'KLF5', 'BAG1', 'MAPT', 'PPM1D', 'UBE2T', 'BIRC5',
                   'CCNB1', 'MYBL2', 'MELK', 'EXO1', 'ORC6L', 'ANLN', 'MDM2', 'KRT5', 'KRT14', 'KRT17', 'MLPH', 'BCL2',
                   'GSTM1', 'XBP1', 'SFRP1']
    cna_genes = ['TP53', 'PIK3CA', 'GATA3', 'CDH1', 'MAP3K1', 'AKT1', 'BRCA1', 'BRCA2', 'MYC', 'CCND1', 'ERBB2',
                 'FGFR1', 'PTEN', 'RB1']
    methylation_genes = ['ESR1', 'PGR', 'BRCA1', 'RASSF1', 'GSTP1', 'CDH1', 'APC', 'RARb']

    print("\nLoading preprocessed data...")
    paths = {
        'cna': {'orig': os.path.join(data_dir, 'cna_data.csv'), 'fe': os.path.join(data_dir, 'cna_data_fe.csv')},
        'met': {'orig': os.path.join(data_dir, 'met_data.csv'), 'fe': os.path.join(data_dir, 'met_data_fe.csv')},
        'mrna': {'orig': os.path.join(data_dir, 'mrna_data.csv'), 'fe': os.path.join(data_dir, 'mrna_data_fe.csv')},
        'rppa': {'orig': os.path.join(data_dir, 'rppa_data.csv'), 'fe': os.path.join(data_dir, 'rppa_data_fe.csv')}
    }

    cna_df = pd.read_csv(paths['cna']['orig'])
    cna_df_filtered = filter_dataframe(cna_df, cna_genes, "CNA")
    cna_df_filtered.to_csv(paths['cna']['fe'], index=False)

    met_df = pd.read_csv(paths['met']['orig'])
    met_df_filtered = filter_methylation_dataframe(met_df, methylation_genes)
    met_df_filtered.to_csv(paths['met']['fe'], index=False)

    mrna_df = pd.read_csv(paths['mrna']['orig'])
    mrna_df_filtered = filter_dataframe(mrna_df, pam50_genes, "mRNA")
    mrna_df_filtered.to_csv(paths['mrna']['fe'], index=False)

    rppa_df = pd.read_csv(paths['rppa']['orig'])
    rppa_df_filtered = filter_dataframe(rppa_df, pam50_genes, "RPPA")
    rppa_df_filtered.to_csv(paths['rppa']['fe'], index=False)

    print(f"\n--- Feature Engineering for {cancer_type.upper()} Complete ---")
    print("All feature-engineered files saved with '_fe.csv' suffix.")


if __name__ == '__main__':
    apply_brca_feature_engineering()