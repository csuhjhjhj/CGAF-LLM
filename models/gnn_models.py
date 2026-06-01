"""
GNN models for CGAF-LLM.

The main encoder is a GAT enhanced with Layer-wise Attention Fusion (LAF) and
optional Edge-Dropout Graph Contrastive Learning (SGL-ED). LightGCN and
GraphSAGE are kept for comparison experiments.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv, MessagePassing
from torch_geometric.utils import add_self_loops, degree
import numpy as np
import time


class GAT(nn.Module):
    """
    Graph Attention Network for user-item embedding learning.

    When ``use_laf`` is enabled, the model returns a learned attention-weighted
    fusion over the input embedding and every GAT layer, matching the LAF module
    described in the CGAF-LLM paper.
    """
    def __init__(self, num_users, num_items, embedding_dim=64, 
                 num_layers=2, num_heads=8, dropout=0.1, use_laf=True):
        super(GAT, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.use_laf = use_laf
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = embedding_dim if i == 0 else embedding_dim * num_heads
            out_dim = embedding_dim
            heads = num_heads if i < num_layers - 1 else 1
            concat = i < num_layers - 1
            
            self.gat_layers.append(
                GATConv(in_dim, out_dim, heads=heads, dropout=dropout, concat=concat)
            )
        
        self.dropout = nn.Dropout(dropout)
        if use_laf:
            hidden_dim = max(1, embedding_dim // 2)
            self.laf_mlp = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def forward(self, edge_index):
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        layer_outputs = [x]
        
        for i, layer in enumerate(self.gat_layers):
            x = layer(x, edge_index)
            if i < len(self.gat_layers) - 1:
                x = F.elu(x)
                x = self.dropout(x)
            layer_outputs.append(x)

        if self.use_laf:
            x = self.layer_wise_attention_fusion(layer_outputs)
        
        # Split back to user and item embeddings
        user_emb = x[:self.num_users]
        item_emb = x[self.num_users:]
        
        return user_emb, item_emb

    def layer_wise_attention_fusion(self, layer_outputs):
        """Fuse layer outputs with learned global layer-attention weights."""
        pooled = torch.stack([h.mean(dim=0) for h in layer_outputs], dim=0)
        scores = self.laf_mlp(pooled).squeeze(-1)
        weights = torch.softmax(scores, dim=0)
        stacked = torch.stack(layer_outputs, dim=0)
        return torch.sum(weights.view(-1, 1, 1) * stacked, dim=0)
    
    def get_embeddings(self, edge_index):
        with torch.no_grad():
            return self.forward(edge_index)


class LightGCN(nn.Module):
    """
    LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation
    For comparison with GAT as requested by reviewers.
    """
    def __init__(self, num_users, num_items, embedding_dim=64, num_layers=3):
        super(LightGCN, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def compute_normalized_adj(self, edge_index, num_nodes):
        """Compute normalized adjacency matrix for LightGCN."""
        row, col = edge_index
        deg = degree(row, num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        return edge_index, norm
    
    def forward(self, edge_index):
        num_nodes = self.num_users + self.num_items
        
        # Compute normalization
        edge_index, norm = self.compute_normalized_adj(edge_index, num_nodes)
        
        # Initial embeddings
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        
        # Layer-wise propagation
        all_embeddings = [x]
        
        for _ in range(self.num_layers):
            # Sparse matrix multiplication for message passing
            row, col = edge_index
            out = torch.zeros_like(x)
            out.scatter_add_(0, row.unsqueeze(1).expand_as(x[col]), x[col] * norm.unsqueeze(1))
            x = out
            all_embeddings.append(x)
        
        # Mean pooling over layers
        final_embedding = torch.stack(all_embeddings, dim=0).mean(dim=0)
        
        user_emb = final_embedding[:self.num_users]
        item_emb = final_embedding[self.num_users:]
        
        return user_emb, item_emb
    
    def get_embeddings(self, edge_index):
        with torch.no_grad():
            return self.forward(edge_index)


class GraphSAGE(nn.Module):
    """
    GraphSAGE for recommendation.
    For comparison with GAT as requested by reviewers.
    """
    def __init__(self, num_users, num_items, embedding_dim=64, 
                 num_layers=2, aggregator='mean'):
        super(GraphSAGE, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        
        # Embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        # SAGE layers
        self.sage_layers = nn.ModuleList()
        for i in range(num_layers):
            self.sage_layers.append(
                SAGEConv(embedding_dim, embedding_dim, aggr=aggregator)
            )
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
    
    def forward(self, edge_index):
        x = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        
        for i, layer in enumerate(self.sage_layers):
            x = layer(x, edge_index)
            if i < len(self.sage_layers) - 1:
                x = F.relu(x)
        
        user_emb = x[:self.num_users]
        item_emb = x[self.num_users:]
        
        return user_emb, item_emb
    
    def get_embeddings(self, edge_index):
        with torch.no_grad():
            return self.forward(edge_index)


class BPRLoss(nn.Module):
    """Bayesian Personalized Ranking Loss."""
    def __init__(self):
        super(BPRLoss, self).__init__()
    
    def forward(self, user_emb, pos_item_emb, neg_item_emb):
        pos_scores = torch.sum(user_emb * pos_item_emb, dim=1)
        neg_scores = torch.sum(user_emb * neg_item_emb, dim=1)
        loss = -torch.mean(F.logsigmoid(pos_scores - neg_scores))
        return loss


def edge_dropout(edge_index, drop_rate):
    """Randomly drop edges for SGL-ED dual-view contrastive learning."""
    if drop_rate <= 0:
        return edge_index
    keep = torch.rand(edge_index.size(1), device=edge_index.device) > drop_rate
    if keep.sum() == 0:
        return edge_index
    return edge_index[:, keep]


def info_nce_loss(z1, z2, temperature=0.2):
    """In-batch InfoNCE loss between two stochastic graph views."""
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = torch.matmul(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (
        F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
    )


class GNNTrainer:
    """
    Unified trainer for all GNN models.
    Tracks computational cost as requested by reviewers.
    """
    def __init__(self, model, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.training_time = 0
        self.inference_times = []
        
    def train(self, edge_index, train_data, num_items, 
              epochs=100, lr=0.001, weight_decay=1e-5, 
              batch_size=1024, patience=10, contrastive_weight=0.0,
              edge_dropout_rate=0.2, temperature=0.2):
        """Train the GNN model with BPR and optional SGL-ED InfoNCE loss."""
        
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        criterion = BPRLoss()
        
        edge_index = edge_index.to(self.device)
        
        # Prepare training samples
        train_users = []
        train_pos_items = []
        for user_idx, items in train_data:
            for item in items:
                train_users.append(user_idx)
                train_pos_items.append(item)
        
        train_users = torch.tensor(train_users, dtype=torch.long, device=self.device)
        train_pos_items = torch.tensor(train_pos_items, dtype=torch.long, device=self.device)
        
        best_loss = float('inf')
        patience_counter = 0
        
        start_time = time.time()
        
        for epoch in range(epochs):
            self.model.train()
            
            # Shuffle
            perm = torch.randperm(len(train_users))
            train_users = train_users[perm]
            train_pos_items = train_pos_items[perm]
            
            total_loss = 0
            num_batches = 0
            
            for i in range(0, len(train_users), batch_size):
                batch_users = train_users[i:i+batch_size]
                batch_pos = train_pos_items[i:i+batch_size]
                
                # Negative sampling
                batch_neg = torch.randint(0, num_items, (len(batch_users),), 
                                         device=self.device)
                
                optimizer.zero_grad()
                
                user_emb, item_emb = self.model(edge_index)
                
                user_e = user_emb[batch_users]
                pos_e = item_emb[batch_pos]
                neg_e = item_emb[batch_neg]
                
                loss = criterion(user_e, pos_e, neg_e)

                if contrastive_weight > 0:
                    view1 = edge_dropout(edge_index, edge_dropout_rate)
                    view2 = edge_dropout(edge_index, edge_dropout_rate)
                    user_v1, item_v1 = self.model(view1)
                    user_v2, item_v2 = self.model(view2)
                    unique_users = torch.unique(batch_users)
                    unique_items = torch.unique(torch.cat([batch_pos, batch_neg]))
                    con_loss = (
                        info_nce_loss(user_v1[unique_users], user_v2[unique_users], temperature)
                        + info_nce_loss(item_v1[unique_items], item_v2[unique_items], temperature)
                    )
                    loss = loss + contrastive_weight * con_loss
                
                # L2 regularization
                reg_loss = weight_decay * (
                    user_e.norm(2).pow(2) + 
                    pos_e.norm(2).pow(2) + 
                    neg_e.norm(2).pow(2)
                ) / len(batch_users)
                
                total_loss_batch = loss + reg_loss
                total_loss_batch.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}", flush=True)
            
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}", flush=True)
                break
        
        self.training_time = time.time() - start_time
        print(f"  Training done: {self.training_time:.2f}s, final_loss={avg_loss:.4f}", flush=True)
        
        return self.training_time
    
    def get_embeddings(self, edge_index):
        """Get embeddings with inference time tracking."""
        edge_index = edge_index.to(self.device)
        
        start_time = time.time()
        self.model.eval()
        user_emb, item_emb = self.model.get_embeddings(edge_index)
        inference_time = time.time() - start_time
        
        self.inference_times.append(inference_time)
        
        return user_emb.cpu().numpy(), item_emb.cpu().numpy(), inference_time
    
    def get_training_stats(self):
        """Return training statistics for computational cost analysis."""
        return {
            'training_time': self.training_time,
            'avg_inference_time': np.mean(self.inference_times) if self.inference_times else 0,
            'model_params': sum(p.numel() for p in self.model.parameters()),
        }
