import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

def load_adj(dataset_name):
    # Expected format: adj.csv with columns: [src, dst, weight]
    adj_24 = pd.read_csv("./data/adj.csv", dtype=float)
    row = np.array(adj_24.iloc[:, 0], dtype=int)
    col = np.array(adj_24.iloc[:, 1], dtype=int)
    data = np.array(adj_24.iloc[:, 2])
    # infer num nodes from edge list (avoid hard-coding)
    n_vertex = max(int(row.max()), int(col.max())) + 1
    adj = sp.coo_matrix((data,(row,col)), shape=(n_vertex, n_vertex)).tocsc()
    return adj, n_vertex

def load_data(dataset_name, len_train, len_val):
    dataset_path = './data'
    if dataset_name == 'mydata':
        vel = pd.read_csv(os.path.join(dataset_path, 'single_feature.csv'),sep=",",encoding='utf-8')
        vel = vel.set_index('Date')    
    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}. For this repo, use --dataset mydata.")
    train = vel[: len_train]
    val = vel[len_train: len_train + len_val]
    test = vel[len_train + len_val:]
    return train, val, test

def data_transform(data, n_his, n_pred, device):
    # produce data slices for x_data and y_data
    n_vertex = data.shape[1]
    len_record = len(data)
    num = len_record - n_his - n_pred

    x = np.zeros([num, 1, n_his, n_vertex])
    y = np.zeros([num, n_vertex])

    for i in range(num):
        head = i
        tail = i + n_his
        x[i, :, :, :] = data[head: tail].reshape(1, n_his, n_vertex)
        y[i] = data[tail + n_pred - 1]

    return torch.Tensor(x).to(device), torch.Tensor(y).to(device)
