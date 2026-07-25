import os
import torch
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def batch_PSNR_aligned(prd_img, tar_img):

    prd = (prd_img + 1.0) / 2.0
    tar = (tar_img + 1.0) / 2.0
    prd = torch.clamp(prd, 0, 1).double()
    tar = torch.clamp(tar, 0, 1).double()
    mse = torch.mean((prd - tar) ** 2)
    if mse < 1e-10:
        return 100.0
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
    return psnr.item()


def plot_metrics(history, save_dir):

    for name, values in history.items():
        if not values:
            continue
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, len(values) + 1), values, marker='o', label=name)
        plt.xlabel('Epoch')
        plt.ylabel(name)
        plt.title(f'{name.upper()} Trend')
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, f'trend_{name}.png'))
        plt.close()


def run_validation(model, val_loader):

    model.eval()
    sum_psnr = 0.0
    dataset_size = len(val_loader)

    print(f"tarting validation, number of samples: {dataset_size}...")
    for i, data in enumerate(val_loader):
        model.set_input(data)
        with torch.no_grad():
            model.forward()
        sum_psnr += batch_PSNR_aligned(model.out_Synshadowfree, model.Syn_shadowfree)

    avg_psnr = sum_psnr / dataset_size
    return avg_psnr