import logging
import os
import argparse
import math
import random
import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils as utils

from script import dataloader, utility, earlystopping
from model import models

def set_env(seed):
    # Set available CUDA devices
    # This option is crucial for an multi-GPU device
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    # os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    # os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        # Some ops may not support deterministic mode on all platforms.
        pass


def get_parameters():
    parser = argparse.ArgumentParser(description='STGCN')  # CLI args
    parser.add_argument('--enable_cuda', type=bool, default=True, help='enable CUDA, default as True')
    parser.add_argument('--seed', type=int, default=42, help='set the random seed for stabilizing experiment results')
    parser.add_argument('--dataset', type=str, default='mydata', choices=['mydata', 'metr-la', 'pems-bay', 'pemsd7-m'])
    parser.add_argument('--n_his', type=int, default=12)  # history length (timesteps)
    parser.add_argument('--n_pred', type=int, default=3,  # predict the 3rd future step
                        help='the number of time interval for predcition, default as 3')
    parser.add_argument('--time_intvl', type=int, default=6)
    parser.add_argument('--Kt', type=int, default=3)  # temporal kernel size
    parser.add_argument('--stblock_num', type=int, default=2)
    parser.add_argument('--act_func', type=str, default='glu', choices=['glu', 'gtu'])
    parser.add_argument('--Ks', type=int, default=3, choices=[3, 2])  # spatial kernel size
    parser.add_argument('--graph_conv_type', type=str, default='cheb_graph_conv',
                        choices=['cheb_graph_conv', 'graph_conv'])
    parser.add_argument('--gso_type', type=str, default='sym_norm_lap',
                        choices=['sym_norm_lap', 'rw_norm_lap', 'sym_renorm_adj', 'rw_renorm_adj'])
    parser.add_argument('--enable_bias', type=bool, default=True, help='default as True')
    parser.add_argument('--droprate', type=float, default=0.05)  # dropout rate
    parser.add_argument('--lr', type=float, default=0.0005, help='learning rate')  # learning rate
    parser.add_argument('--weight_decay_rate', type=float, default=0.0005, help='weight decay (L2 penalty)')  # weight decay
    parser.add_argument('--batch_size', type=int, default=128)  # batch size
    parser.add_argument('--epochs', type=int, default=80, help='epochs, default as 80')  # epochs
    parser.add_argument('--opt', type=str, default='adam', help='optimizer, default as adam')
    parser.add_argument('--step_size', type=int, default=15)  # LR decay step
    parser.add_argument('--gamma', type=float, default=0.85)  # LR decay gamma
    parser.add_argument('--patience', type=int, default=30, help='early stopping patience')
    args = parser.parse_args()
    print('Training configs: {}'.format(args))

    # For stable experiment results
    set_env(args.seed)

    # Running in Nvidia GPU (CUDA) or CPU
    if args.enable_cuda and torch.cuda.is_available():
        # Set available CUDA devices
        # This option is crucial for multiple GPUs
        # 'cuda' ≡ 'cuda:0'
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    Ko = args.n_his - (args.Kt - 1) * 2 * args.stblock_num

    # blocks: settings of channel size in st_conv_blocks and output layer,
    # using the bottleneck design in st_conv_blocks
    blocks = []
    train_losses = []
    val_losses = []
    blocks.append([1])
    for l in range(args.stblock_num):
        blocks.append([64, 16, 64])
    if Ko == 0:  # handled by the output head
        blocks.append([128])
    elif Ko > 0:
        blocks.append([128, 128])
    blocks.append([1])  # final output channel (single feature)

    return args, device, blocks, train_losses, val_losses


def data_preparate(args, device):
    adj, n_vertex = dataloader.load_adj(args.dataset)
    gso = utility.calc_gso(adj, args.gso_type)
    if args.graph_conv_type == 'cheb_graph_conv':
        gso = utility.calc_chebynet_gso(gso)
    gso = gso.toarray()
    gso = gso.astype(dtype=np.float32)
    args.gso = torch.from_numpy(gso).to(device)

    dataset_path = './data'
    data_col = pd.read_csv(os.path.join(dataset_path, 'single_feature.csv'),sep=',',encoding='utf-8').shape[0]
    # recommended dataset split rate as train: val: test = 60: 20: 20, 70: 15: 15 or 80: 10: 10
    # using dataset split rate as train: val: test = 70: 15: 15
    val_and_test_rate = 0.15

    len_val = int(math.floor(data_col * val_and_test_rate))
    len_test = int(math.floor(data_col * val_and_test_rate))
    len_train = int(data_col - len_val - len_test)

    train, val, test = dataloader.load_data(args.dataset, len_train, len_val)
    zscore = preprocessing.StandardScaler()  # z-score normalization
    train = zscore.fit_transform(train)
    val = zscore.transform(val)
    test = zscore.transform(test)

    x_train, y_train = dataloader.data_transform(train, args.n_his, args.n_pred, device)
    x_val, y_val = dataloader.data_transform(val, args.n_his, args.n_pred, device)
    x_test, y_test = dataloader.data_transform(test, args.n_his, args.n_pred, device)

    train_data = utils.data.TensorDataset(x_train, y_train)
    train_iter = utils.data.DataLoader(dataset=train_data, batch_size=args.batch_size, shuffle=False)
    val_data = utils.data.TensorDataset(x_val, y_val)
    val_iter = utils.data.DataLoader(dataset=val_data, batch_size=args.batch_size, shuffle=False)
    test_data = utils.data.TensorDataset(x_test, y_test)
    test_iter = utils.data.DataLoader(dataset=test_data, batch_size=args.batch_size, shuffle=False)

    return n_vertex, zscore, train_iter, val_iter, test_iter


class SmoothLoss(nn.Module):
    """Combined loss: MSE + smoothness penalty."""
    def __init__(self, alpha=0.1):
        super(SmoothLoss, self).__init__()
        self.mse = nn.MSELoss()
        self.alpha = alpha  # smoothness weight
    
    def forward(self, y_pred, y_true):
        # MSE term
        mse_loss = self.mse(y_pred, y_true)
        # Smoothness term: penalize large jumps between adjacent samples
        if y_pred.shape[0] > 1:
            smooth_loss = torch.mean((y_pred[1:] - y_pred[:-1]) ** 2)
            total_loss = mse_loss + self.alpha * smooth_loss
        else:
            total_loss = mse_loss
        return total_loss

def prepare_model(args, blocks, n_vertex):
    # SmoothLoss: larger alpha -> smoother predictions
    loss = SmoothLoss(alpha=0.15)
    es = earlystopping.EarlyStopping(mode='min', min_delta=0.0, patience=args.patience)

    if args.graph_conv_type == 'cheb_graph_conv':
        model = models.STGCNChebGraphConv(args, blocks, n_vertex).to(device)
    else:
        model = models.STGCNGraphConv(args, blocks, n_vertex).to(device)

    if args.opt == "rmsprop":
        optimizer = optim.RMSprop(model.parameters(), lr=args.lr, weight_decay=args.weight_decay_rate)
    elif args.opt == "adam":
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay_rate, amsgrad=False)
    elif args.opt == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay_rate, amsgrad=False)
    else:
        raise NotImplementedError(f'ERROR: The optimizer {args.opt} is not implemented.')

    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    # StepLR is updated once per epoch (see train()).
    return loss, es, model, optimizer, scheduler


def train(loss, args, optimizer, scheduler, es, model, train_iter, val_iter, train_losses, val_losses):
    best_val_loss = float('inf')
    best_epoch = 0
    
    for epoch in range(args.epochs):
        l_sum, n = 0.0, 0  # 'l_sum' is epoch sum loss, 'n' is epoch instance number
        model.train()
        for x, y in tqdm.tqdm(train_iter):
            y_pred = model(x).view(len(x), -1)  # [batch_size, num_nodes]
            l = loss(y_pred, y)
            optimizer.zero_grad()
            l.backward()
            optimizer.step()
            l_sum += l.item() * y.shape[0]
            n += y.shape[0]
        
        # Step LR once per epoch
        scheduler.step()
        
        val_loss = utility.evaluate_model(model, loss, val_iter)
        train_losses.append(l_sum / n)
        val_losses.append(val_loss)
        
        # Save best checkpoint (by val loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': l_sum / n,
                'val_loss': val_loss,
            }, './best_model.pt')
        
        # GPU memory usage
        gpu_mem_alloc = torch.cuda.max_memory_allocated() / 1000000 if torch.cuda.is_available() else 0
        print('Epoch: {:03d} | Lr: {:.20f} | Train loss: {:.6f} | Val loss: {:.6f} | GPU occupy: {:.6f} MiB'. \
              format(epoch + 1, optimizer.param_groups[0]['lr'], l_sum / n, val_loss, gpu_mem_alloc))

        if es.step(val_loss):
            print(f'Early stopping at epoch {epoch + 1}.')
            break
    
    print(f'\nBest model saved at epoch {best_epoch} | Val loss: {best_val_loss:.6f}')
    return train_losses, val_losses


"""这里的 `test()` 会返回预测序列，并做平滑/可视化。"""

def smooth_predictions(predictions, window_size=5, method='gaussian'):
    """
    Smooth predictions over time.
    
    Args:
        predictions: array of shape (num_samples, num_nodes)
        window_size: smoothing window
        method: 'moving_avg' | 'exponential' | 'gaussian' | 'savgol'
    
    Returns:
        Smoothed predictions (same shape as input)
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import savgol_filter
    
    smoothed = predictions.copy()
    
    if method == 'moving_avg':
        # moving average
        for i in range(predictions.shape[1]):
            df = pd.DataFrame({'value': predictions[:, i]})
            smoothed[:, i] = df['value'].rolling(window=window_size, center=True, min_periods=1).mean().values
    
    elif method == 'exponential':
        # exponentially weighted moving average
        for i in range(predictions.shape[1]):
            df = pd.DataFrame({'value': predictions[:, i]})
            smoothed[:, i] = df['value'].ewm(span=window_size, adjust=False).mean().values
    
    elif method == 'gaussian':
        # gaussian smoothing
        sigma = window_size / 3.0
        for i in range(predictions.shape[1]):
            smoothed[:, i] = gaussian_filter1d(predictions[:, i], sigma=sigma, mode='nearest')
    
    elif method == 'savgol':
        # Savitzky–Golay filter (keeps trend)
        window = min(window_size, len(predictions) - 1)
        if window % 2 == 0:
            window -= 1
        for i in range(predictions.shape[1]):
            smoothed[:, i] = savgol_filter(predictions[:, i], window_length=window, polyorder=3, mode='nearest')
    
    return smoothed

@torch.no_grad()
def test(zscore, loss, model, test_iter, args):
    model.eval()
    predictions = []
    ground_truth = []

    for x, y in test_iter:
        y_pred = model(x).view(len(x), -1)
        predictions.append(y_pred.cpu().numpy())
        ground_truth.append(y.cpu().numpy())

    predictions = np.concatenate(predictions, axis=0)
    ground_truth = np.concatenate(ground_truth, axis=0)
    
    test_MSE = utility.evaluate_model(model, loss, test_iter)
    test_MAE, test_RMSE, test_WMAPE = utility.evaluate_metric(model, test_iter, zscore)
    
    # inverse transform
    predictions_raw = zscore.inverse_transform(predictions)
    ground_truth = zscore.inverse_transform(ground_truth)
    
    # 对预测结果做平滑，减少高频抖动（可按需关掉/替换）
    predictions_smoothed = smooth_predictions(predictions_raw, window_size=7, method='gaussian')
    
    print(f'Dataset {args.dataset:s} | Test loss {test_MSE:.6f} | MAE {test_MAE:.6f} | RMSE {test_RMSE:.6f} | WMAPE {test_WMAPE:.8f}')

    # 打印预测值和真实值
    print("\n预测值(原始):")
    print(predictions_raw)
    print(f"形状: {predictions_raw.shape}")
    print("\n预测值(平滑后):")
    print(predictions_smoothed)
    print(f"形状: {predictions_smoothed.shape}")
    print("\n真实值:")
    print(ground_truth)
    print(f"形状: {ground_truth.shape}")
    print()

    return predictions_raw, predictions_smoothed, ground_truth

if __name__ == "__main__":
    # Console logging only (add file handler if needed)
    logging.basicConfig(level=logging.INFO)

    args, device, blocks, train_losses, val_losses = get_parameters()
    n_vertex, zscore, train_iter, val_iter, test_iter = data_preparate(args, device)
    loss, es, model, optimizer, scheduler = prepare_model(args, blocks, n_vertex)
    
    # train
    train(loss, args, optimizer, scheduler, es, model, train_iter, val_iter, train_losses, val_losses)
    
    # test
    predictions_raw, predictions_smoothed, ground_truth = test(zscore, loss, model, test_iter, args)
    
    # Per-node error stats: raw vs smoothed
    print("\n各监测点预测误差(原始 vs 平滑):")
    titles = pd.read_csv('./data/single_feature.csv',sep=',', index_col="Date", encoding='utf-8').columns
    
    error_stats = []
    for i, title in enumerate(titles):
        node_pred_raw = predictions_raw[:, i]
        node_pred_smooth = predictions_smoothed[:, i]
        node_truth = ground_truth[:, i]
        
        # raw prediction error
        mae_raw = np.mean(np.abs(node_pred_raw - node_truth))
        rmse_raw = np.sqrt(np.mean((node_pred_raw - node_truth)**2))
        mape_raw = np.mean(np.abs((node_pred_raw - node_truth) / (node_truth + 1e-8))) * 100
        
        # smoothed prediction error
        mae_smooth = np.mean(np.abs(node_pred_smooth - node_truth))
        rmse_smooth = np.sqrt(np.mean((node_pred_smooth - node_truth)**2))
        mape_smooth = np.mean(np.abs((node_pred_smooth - node_truth) / (node_truth + 1e-8))) * 100
        
        # basic stats
        mean_val = np.mean(node_truth)
        std_val = np.std(node_truth)
        range_val = np.max(node_truth) - np.min(node_truth)
        
        error_stats.append({
            '监测点': title,
            'MAE_原始': mae_raw,
            'MAE_平滑': mae_smooth,
            'RMSE_原始': rmse_raw,
            'RMSE_平滑': rmse_smooth,
            'MAPE(%)_原始': mape_raw,
            'MAPE(%)_平滑': mape_smooth,
            '均值': mean_val,
            '标准差': std_val,
            '范围': range_val
        })
        
        print(f"{title:12s} | 原始 MAE: {mae_raw:6.3f} → 平滑 MAE: {mae_smooth:6.3f} | "
              f"原始 RMSE: {rmse_raw:6.3f} → 平滑 RMSE: {rmse_smooth:6.3f}")
    
    error_df = pd.DataFrame(error_stats)
    error_df.to_csv('node_error_analysis.csv', index=False, encoding='utf-8-sig')
    print("误差分析已保存: node_error_analysis.csv\n")

    # training/validation loss curve
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig('training_loss_curve.png', dpi=300, bbox_inches='tight')
    print("训练损失曲线已保存: training_loss_curve.png")
    plt.close()

    # predictions vs ground truth (raw vs smoothed)
    num_samples, num_nodes = predictions_smoothed.shape
    titles = pd.read_csv('./data/single_feature.csv',sep=',', index_col="Date", encoding='utf-8').columns
    num_plots = min(num_nodes, len(titles))  # number of nodes to plot

    num_cols = 4  # subplots per row
    num_rows = math.ceil(num_plots / num_cols)

    plt.figure(figsize=(20, 4 * num_rows))
    plt.rcParams['font.sans-serif'] = ['SimHei']  # font for Chinese labels
    plt.rcParams['axes.unicode_minus'] = False
    
    for i in range(num_plots):
        plt.subplot(num_rows, num_cols, i + 1)
        # plot node i over time
        plt.plot(ground_truth[:, i], label='真实值', color='#2E7D32', linewidth=2.5, alpha=0.8)
        plt.plot(predictions_smoothed[:, i], label='平滑预测', color='#1565C0', linewidth=2, alpha=0.85, linestyle='-')
        plt.plot(predictions_raw[:, i], label='原始预测', color='#FF6F00', linewidth=1, alpha=0.4, linestyle='--')
        
        plt.xlabel('样本序号', fontsize=10)
        plt.ylabel('数值', fontsize=10)
        plt.title(f'{titles[i]} - 预测对比', fontsize=12, fontweight='bold')
        plt.legend(loc='best', fontsize=9, framealpha=0.9)
        plt.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('predictions_vs_groundtruth.png', dpi=300, bbox_inches='tight')
    print("预测对比图已保存: predictions_vs_groundtruth.png")
    plt.close()
    
    # smoothing comparison (subset of nodes)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # show first 6 nodes
    for i in range(min(6, num_plots)):
        ax = axes[i]
        ax.plot(ground_truth[:, i], label='真实值', color='#2E7D32', linewidth=2.5, alpha=0.9, zorder=3)
        ax.plot(predictions_smoothed[:, i], label='平滑预测', color='#1565C0', linewidth=2.2, alpha=0.85, zorder=2)
        ax.plot(predictions_raw[:, i], label='原始预测', color='#FF6F00', linewidth=1.2, alpha=0.5, linestyle='--', zorder=1)
        
        # improvement after smoothing
        mae_raw = np.mean(np.abs(predictions_raw[:, i] - ground_truth[:, i]))
        mae_smooth = np.mean(np.abs(predictions_smoothed[:, i] - ground_truth[:, i]))
        improvement = ((mae_raw - mae_smooth) / mae_raw) * 100
        
        ax.set_xlabel('样本序号', fontsize=10)
        ax.set_ylabel('数值', fontsize=10)
        ax.set_title(f'{titles[i]}\n(平滑改进: {improvement:.1f}%)', fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=9, framealpha=0.95)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('smoothing_comparison.png', dpi=300, bbox_inches='tight')
    print("平滑对比详图已保存: smoothing_comparison.png")
    plt.close()
    
    # per-node metric comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    x_pos = np.arange(len(error_df))
    width = 0.35
    
    # 1) MAE: raw vs smoothed
    axes[0, 0].bar(x_pos - width/2, error_df['MAE_原始'], width, label='原始预测', color='#FF6F00', alpha=0.7)
    axes[0, 0].bar(x_pos + width/2, error_df['MAE_平滑'], width, label='平滑预测', color='#1565C0', alpha=0.7)
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(error_df['监测点'], rotation=45, ha='right', fontsize=9)
    axes[0, 0].set_ylabel('MAE', fontsize=11)
    axes[0, 0].set_title('各监测点MAE对比 (原始 vs 平滑)', fontsize=12, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(axis='y', alpha=0.3, linestyle='--')
    
    # 2) RMSE: raw vs smoothed
    axes[0, 1].bar(x_pos - width/2, error_df['RMSE_原始'], width, label='原始预测', color='#FF6F00', alpha=0.7)
    axes[0, 1].bar(x_pos + width/2, error_df['RMSE_平滑'], width, label='平滑预测', color='#1565C0', alpha=0.7)
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(error_df['监测点'], rotation=45, ha='right', fontsize=9)
    axes[0, 1].set_ylabel('RMSE', fontsize=11)
    axes[0, 1].set_title('各监测点RMSE对比 (原始 vs 平滑)', fontsize=12, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(axis='y', alpha=0.3, linestyle='--')
    
    # 3) MAPE: raw vs smoothed
    axes[1, 0].bar(x_pos - width/2, error_df['MAPE(%)_原始'], width, label='原始预测', color='#FF6F00', alpha=0.7)
    axes[1, 0].bar(x_pos + width/2, error_df['MAPE(%)_平滑'], width, label='平滑预测', color='#1565C0', alpha=0.7)
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(error_df['监测点'], rotation=45, ha='right', fontsize=9)
    axes[1, 0].set_ylabel('MAPE (%)', fontsize=11)
    axes[1, 0].set_title('各监测点MAPE对比 (原始 vs 平滑)', fontsize=12, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(axis='y', alpha=0.3, linestyle='--')
    
    # 4) improvement (%)
    improvement_mae = ((error_df['MAE_原始'] - error_df['MAE_平滑']) / error_df['MAE_原始'] * 100)
    colors = ['#2E7D32' if x > 0 else '#C62828' for x in improvement_mae]
    axes[1, 1].bar(x_pos, improvement_mae, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(error_df['监测点'], rotation=45, ha='right', fontsize=9)
    axes[1, 1].set_ylabel('改进百分比 (%)', fontsize=11)
    axes[1, 1].set_title('平滑处理带来的MAE改进', fontsize=12, fontweight='bold')
    axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    axes[1, 1].grid(axis='y', alpha=0.3, linestyle='--')
    
    # add value labels
    for i, (idx, val) in enumerate(zip(x_pos, improvement_mae)):
        axes[1, 1].text(idx, val + 0.5 if val > 0 else val - 0.5, f'{val:.1f}%', 
                       ha='center', va='bottom' if val > 0 else 'top', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('node_error_comparison.png', dpi=300, bbox_inches='tight')
    print("节点误差对比图已保存: node_error_comparison.png")
    plt.close()
    
    print("\n训练结束，生成文件：")
    print("- training_loss_curve.png")
    print("- predictions_vs_groundtruth.png")
    print("- smoothing_comparison.png")
    print("- node_error_comparison.png")
    print("- node_error_analysis.csv")
    print("- best_model.pt")
