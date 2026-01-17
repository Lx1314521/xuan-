import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

### Provide the adjacency file for your graph (see the example format in ./data/adj.csv)
adj_24 = pd.read_csv('./data/adj.csv',dtype=float)

def load_adj(dataset_name):
    # NOTE: `10` is the number of nodes (adjust to your own data)
    row  = np.array(adj_24.iloc[:,0])
    col  = np.array(adj_24.iloc[:,1])
    data = np.array(adj_24.iloc[:,2])
    
    # filter edges with node id >= 10 (because we assume 10 nodes here)
    mask = (row < 10) & (col < 10)
    row = row[mask]
    col = col[mask]
    data = data[mask]
    
    adj = sp.coo_matrix((data,(row,col)), shape=(10,10))
    n_vertex = 10
    row_indices = torch.tensor(adj.row, dtype=torch.long)
    col_indices = torch.tensor(adj.col, dtype=torch.long)
    values = torch.tensor(adj.data, dtype=torch.float)
    shape = torch.Size(adj.shape)
    A = torch.sparse_coo_tensor(indices=torch.stack([row_indices, col_indices]),
                                          values=values,
                                          size=shape)
    A = A.to_dense()
    return A, n_vertex

def load_data(dataset_path, len_train, len_val):
    # NOTE: this is a hard-coded local path in the original script
    data = np.load('D:/STGCN-pytorch-multifeatures/data.npz',allow_pickle=True)['data']
    # Load the merged_data from the npz file
    means = np.mean(data, axis=(0))  # mean per node/feature
    stds = np.std(data, axis=(0))    # std per node/feature
    X = (data - means) / stds
    # Extract train, val, and test sets
    train = X[:len_train, :, :]
    val = X[len_train:len_train + len_val, :, :]
    test = X[len_train + len_val:, :, :]
    return train, val, test, means, stds

def data_transform(data, n_his, n_pred, device):
    # produce data slices for x_data and y_data
    n_vertex = data.shape[1]
    len_record = len(data)
    num = len_record - n_his - n_pred
    
    # NOTE: `5` is the number of node features (adjust if your features change)
    x = np.zeros([num, 5, n_his, n_vertex])
    y = np.zeros([num, n_vertex, 1])

    for i in range(num):
        head = i
        tail = i + n_his
        x[i, :, :, :] = np.transpose(data[head: tail], (2, 0, 1))
        y[i,:,0] = data[tail + n_pred - 1,:,0]

    return torch.Tensor(x).to(device), torch.Tensor(y).to(device)
