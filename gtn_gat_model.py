import torch
import torch.nn as nn
from gtn import GTN
from gat import omicsGAT
from fusion import CoAttentionFusion


class EndToEndModel(nn.Module):
    def __init__(self, num_edge_types, gat_in_features, gat_n_hid, n_class,
                 num_gtn_layers=2, num_gtn_channels=2, k=20,
                 coattention_heads=4, coattention_layers=2):  # <-- New tunable params
        super(EndToEndModel, self).__init__()

        self.fusion_layer = CoAttentionFusion(input_dim=gat_in_features,
                                              n_heads=coattention_heads,
                                              num_layers=coattention_layers)

        self.gtn = GTN(num_edge_types=num_edge_types,
                       num_channels=num_gtn_channels,
                       num_layers=num_gtn_layers,
                       k=k)

        self.gat = omicsGAT(nfeat=gat_in_features,
                            nhid=gat_n_hid,
                            nclass=n_class,
                            dropout=0.5,
                            nheads=2,
                            alpha=0.2)

    def forward(self, list_of_adj, list_of_embeddings):
        fused_embedding = self.fusion_layer(list_of_embeddings)
        fused_adj = self.gtn(list_of_adj)
        output = self.gat(fused_embedding, fused_adj)
        return output