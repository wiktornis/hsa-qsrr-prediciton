"""Siec grafowa GIN - jeden z czlonkow konsensusu.

Architektura jest odtwarzana z `features.json` -> `graph`, a wagi wczytywane z
piecu checkpointow w `gin/`. Importy torcha siedza w srodku funkcji, zeby
reszta aplikacji dzialala takze tam, gdzie torcha nie ma (np. przy samym
przegladaniu bazy).
"""
import os

import numpy as np


def build_class(settings):
    """Zwraca klase sieci zgodna z zapisanymi checkpointami."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GINEConv, global_add_pool

    atom_emb = settings["atom_emb"]
    bond_emb = settings["bond_emb"]
    dropout = settings["dropout"]

    def my_conv(node_dim, edge_dim):
        h = nn.Sequential(nn.Linear(node_dim, node_dim, bias=True), nn.ReLU(),
                          nn.Linear(node_dim, node_dim, bias=True))
        return GINEConv(h, edge_dim=edge_dim)

    class MyGNN(nn.Module):
        def __init__(self, node_dim, edge_dim, num_layers):
            super().__init__()
            self.convs = nn.ModuleList(
                [my_conv(node_dim, edge_dim) for _ in range(num_layers)])

        def forward(self, x, edge_index, edge_attr):
            for conv in self.convs:
                x = F.leaky_relu(conv(x, edge_index, edge_attr))
            return x

    class MyFinalNetwork(nn.Module):
        def __init__(self, node_dim, edge_dim, num_layers):
            super().__init__()
            self.atom_encoder = nn.Embedding(118 + 1, atom_emb)
            self.bond_encoder = nn.Embedding(21 + 1, bond_emb)
            node_dim = (node_dim - 1) + atom_emb
            edge_dim = (edge_dim - 1) + bond_emb
            self.gnn = MyGNN(node_dim, edge_dim, num_layers)
            embed_dim = int(node_dim / 2)
            self.head = nn.Sequential(
                nn.BatchNorm1d(node_dim), nn.Dropout(p=dropout),
                nn.Linear(node_dim, embed_dim, bias=True), nn.ReLU(),
                nn.BatchNorm1d(embed_dim), nn.Dropout(p=dropout),
                nn.Linear(embed_dim, 1))

        def forward(self, x, edge_index, edge_attr, batch):
            x0 = self.atom_encoder(x[:, 0].int())
            e0 = self.bond_encoder(edge_attr[:, 0].int())
            x = torch.cat([x0, x[:, 1:]], dim=1)
            edge_attr = torch.cat([e0, edge_attr[:, 1:]], dim=1)
            return self.head(global_add_pool(self.gnn(x, edge_index, edge_attr), batch))

    return MyFinalNetwork


def load_models(bundle_dir, settings):
    """Piec checkpointow z katalogu gin/, na CPU, w trybie eval."""
    import torch
    net_class = build_class(settings)
    models = []
    for i in range(1, int(settings["n_models"]) + 1):
        net = net_class(settings["node_dim"], settings["edge_dim"],
                        settings["num_layers"])
        state = torch.load(os.path.join(bundle_dir, "gin", f"final_inner{i}.model"),
                           map_location="cpu")
        net.load_state_dict(state)
        net.eval()
        models.append(net)
    return models


def to_graph(mol):
    """Graf PyG. None dla czasteczki bez wiazan - GIN jej nie policzy."""
    import torch
    from torch_geometric.data import Data
    if mol is None:
        return None
    id_pairs = ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    atom_pairs = [z for (i, j) in id_pairs for z in ((i, j), (j, i))]
    if not atom_pairs:
        return None
    bonds = (mol.GetBondBetweenAtoms(i, j) for (i, j) in atom_pairs)
    atom_features = [[a.GetAtomicNum(), a.GetDegree(), a.GetNumImplicitHs(),
                      a.GetIsAromatic()] for a in mol.GetAtoms()]
    bond_features = [[b.GetBondType(), b.GetStereo()] for b in bonds]
    return Data(edge_index=torch.LongTensor(list(zip(*atom_pairs))),
                x=torch.FloatTensor(atom_features),
                edge_attr=torch.FloatTensor(bond_features),
                y=torch.FloatTensor([0.0]))


def predict(mols, models, batch_size=200):
    """Srednia z pieciu modeli. NaN tam, gdzie grafu nie da sie zbudowac."""
    import torch
    from torch_geometric.loader import DataLoader
    out = np.full(len(mols), np.nan)
    graphs, keep = [], []
    for i, mol in enumerate(mols):
        graph = to_graph(mol)
        if graph is not None:
            graphs.append(graph)
            keep.append(i)
    if not graphs:
        return out
    loader = DataLoader(graphs, batch_size=int(batch_size), shuffle=False)
    batches = list(loader)
    columns = []
    with torch.no_grad():
        for model in models:
            columns.append(np.concatenate(
                [model(b.x, b.edge_index, b.edge_attr, b.batch).view(-1).numpy()
                 for b in batches]))
    out[keep] = np.column_stack(columns).mean(axis=1)
    return out
