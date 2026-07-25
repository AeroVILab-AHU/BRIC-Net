
import time
import torch
import os
import copy
from collections import defaultdict

from data import create_dataset
from models import create_model
from options.train_options import TrainOptions
from util.visualizer import Visualizer


from util.train_utils import plot_metrics, run_validation

if __name__ == "__main__":
    opt = TrainOptions().parse()

    opt.dataset_mode = "LRP_train"
    opt.netG = "UnetFusion"
    opt.model = "BRIC_net"

    train_loader = create_dataset(opt)


    val_loader = None
    if opt.val_dataroot:
        val_opt = copy.deepcopy(opt)
        val_opt.dataroot = opt.val_dataroot
        val_opt.isTrain = False
        val_opt.batch_size = 1
        val_opt.serial_batches = True
        val_opt.num_threads = 0
        val_loader = create_dataset(val_opt)


    model = create_model(opt)
    model.setup(opt)
    visualizer = Visualizer(opt)

    best_psnr = -1.0
    history = defaultdict(list)
    total_iters = 0


    for epoch in range(opt.epoch_count, opt.niter + opt.niter_decay + 1):
        epoch_start_time = time.time()
        epoch_iter = 0


        for name in model.model_names:
            net = getattr(model, 'net' + name)
            net.train()

        for i, data in enumerate(train_loader):
            iter_start_time = time.time()
            total_iters += opt.batch_size
            epoch_iter += opt.batch_size

            model.set_input(data)
            model.optimize_parameters()

            if epoch_iter % opt.display_freq == 0:

                save_result = total_iters % opt.update_html_freq == 0
                model.compute_visuals()

                visualizer.display_current_results(model.get_current_visuals(), epoch, save_result)

            if epoch_iter % opt.print_freq == 0:
                losses = model.get_current_losses()
                visualizer.print_current_losses(epoch, epoch_iter, losses, time.time() - iter_start_time, 0)


        if val_loader:
            avg_psnr = run_validation(model, val_loader)
            history['psnr'].append(avg_psnr)
            print(f"Epoch {epoch} validation complete | Average PSNR: {avg_psnr:.4f}")

            if avg_psnr > best_psnr:
                best_psnr = avg_psnr
                print(f">>> Updating the best model [best_net_G.pth] (PSNR: {avg_psnr:.4f})")
                model.save_networks('best')

            plot_metrics(history, model.save_dir)

        model.save_networks('latest')
        if epoch % opt.save_epoch_freq == 0:
            model.save_networks(epoch)

        model.update_learning_rate()
        print(f"Epoch {epoch} finished. Time taken: {time.time() - epoch_start_time:.2f}s\n")