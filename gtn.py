import torch
import torch.nn as nn
import torch.nn.functional as F


class GTNLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GTNLayer, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, A):
        E, N, _ = A.shape
        A_reshaped = A.view(E, N * N)
        A_conv_input = A_reshaped.unsqueeze(0)
        Q = self.conv1(A_conv_input).squeeze(0)
        K = self.conv2(A_conv_input).squeeze(0)
        Q_graphs = Q.view(self.out_channels, N, N)
        K_graphs = K.view(self.out_channels, N, N)
        H = torch.bmm(Q_graphs, K_graphs)
        return H


class GTN(nn.Module):
    def __init__(self, num_edge_types, num_channels, num_layers=2, k=20):
        super(GTN, self).__init__()
        self.num_layers = num_layers
        self.num_channels = num_channels
        self.k = k

        self.layers = nn.ModuleList()
        self.layers.append(GTNLayer(num_edge_types, num_channels))
        for _ in range(num_layers - 1):
            self.layers.append(GTNLayer(num_channels, num_channels))

        self.w = nn.Parameter(torch.ones(num_channels))

    def forward(self, A):
        if isinstance(A, list):
            A = torch.stack(A)

        num_nodes = A.shape[1]

        A_normalized = []
        for i in range(A.shape[0]):
            adj = A[i]
            deg_inv = adj.sum(dim=1).pow(-1)
            deg_inv[torch.isinf(deg_inv)] = 0.
            D_inv = torch.diag(deg_inv)
            A_normalized.append(D_inv @ adj)
        A = torch.stack(A_normalized)

        H = A
        for layer in self.layers:
            H = layer(H)

        normalized_w = F.softmax(self.w, dim=0)
        final_adj = torch.sum(H * normalized_w.view(-1, 1, 1), dim=0)
        final_adj = F.softmax(final_adj, dim=1)

        # --- THIS BLOCK IS NOW ROBUST ---
        # Ensure k is not larger than the number of nodes in the graph
        effective_k = min(self.k, num_nodes - 1)

        mask = torch.zeros_like(final_adj)
        # Use the adaptive effective_k instead of self.k
        _, top_k_indices = torch.topk(final_adj, effective_k, dim=1)

        mask.scatter_(1, top_k_indices, 1)
        final_adj_sparse = final_adj * mask

        return final_adj_sparse