import torch
import torch.nn as nn
import torch.nn.functional as F


class CoAttentionFusion(nn.Module):
    """
    Fuses multiple omics embeddings using a Transformer Encoder layer,
    which implements cross-modal co-attention.
    """

    def __init__(self, input_dim, n_heads=4, num_layers=2):
        super(CoAttentionFusion, self).__init__()

        # A TransformerEncoderLayer performs multi-head self-attention on a sequence.
        # By treating the different omics as a sequence, it learns to let them
        # attend to each other (co-attention).
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,  # The dimension of the embeddings
            nhead=n_heads,  # The number of attention heads
            dim_feedforward=input_dim * 2,  # Dimension of the feedforward network
            dropout=0.1,
            activation='relu',
            batch_first=True  # Crucial for our input shape
        )

        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # A final simple attention layer to aggregate the refined embeddings
        self.final_attention = nn.Linear(input_dim, 1)

    def forward(self, omics_embeddings):
        """
        Args:
            omics_embeddings (list of torch.Tensor): A list of embeddings, one for each omic type.
                                                       Each tensor has shape (batch_size, feature_dim).
        Returns:
            torch.Tensor: The fused embedding. Shape: (batch_size, feature_dim)
        """
        # Stack embeddings: (batch_size, num_omics, feature_dim)
        stacked_embeddings = torch.stack(omics_embeddings, dim=1)

        # 1. Co-attention: Pass through the Transformer Encoder
        # The embeddings are refined by attending to each other
        refined_embeddings = self.transformer_encoder(stacked_embeddings)

        # 2. Final Aggregation: Use a simple attention mechanism to get a single vector
        # Get attention scores for the refined embeddings
        attention_scores = self.final_attention(refined_embeddings)
        attention_weights = F.softmax(attention_scores, dim=1)

        # Apply weights and sum to get the final fused embedding
        weighted_sum = torch.sum(refined_embeddings * attention_weights, dim=1)

        return weighted_sum


# You can keep the old one for comparison if you like, but it's not needed.
class AttentionFusion(nn.Module):
    def __init__(self, input_dim, attention_dim):
        super(AttentionFusion, self).__init__()
        self.attention_net = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )

    def forward(self, omics_embeddings):
        stacked_embeddings = torch.stack(omics_embeddings, dim=1)
        num_samples, num_omics, feature_dim = stacked_embeddings.shape
        attention_scores = self.attention_net(stacked_embeddings.view(-1, feature_dim))
        attention_scores = attention_scores.view(num_samples, num_omics)
        attention_weights = F.softmax(attention_scores, dim=1)
        weighted_embeddings = stacked_embeddings * attention_weights.unsqueeze(-1)
        fused_embedding = torch.sum(weighted_embeddings, dim=1)
        return fused_embedding