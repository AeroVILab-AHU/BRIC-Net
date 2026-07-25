import argparse
import os

import torch

import data
import models
from util import util


class BaseOptions:
    """
    This class defines options common to both training and testing phases.
    It also implements helper functions such as parsing, printing, and saving options.
    """

    def __init__(self):
        self.initialized = False

    def initialize(self, parser):

        parser.add_argument(
            "--dataroot",
            required=False,
            default="./datasets/RS_Synshadow",
            help="Path to the root directory of the dataset",
        )


        parser.add_argument(
            "--dir_shadow",
            type=str,
            default="/mnt/BigData/PRSSSD/shadow",
            help="Folder path for real shadow images"
        )
        parser.add_argument(
            "--dir_shadowfree",
            type=str,
            default="/mnt/BigData/PRSSSD/shadowfree",
            help="Folder path for shadow-free background images"
        )
        parser.add_argument(
            "--dir_mask",
            type=str,
            default="/mnt/BigData/AISD/test_real/mask_8",
            help="Folder path for shadow masks"
        )

        parser.add_argument("--name", type=str, default="BRIC-Net")

        parser.add_argument(
            "--gpu_ids",
            type=str,
            default="3",
            help="GPU",
        )
        parser.add_argument(
            "--checkpoints_dir",
            type=str,
            default="./checkpoints",
            help="Path where model weights are saved",
        )

        parser.add_argument(
            "--model",
            type=str,
            default="BRIC_net",
            help="Currently supported:[BRIC_net| test_BRIC_net]",
        )

        parser.add_argument(
            "--input_nc",
            type=int,
            default=3,
            help="Number of input image channels: 3 for RGB",
        )
        parser.add_argument(
            "--output_nc",
            type=int,
            default=3,
            help="Number of output image channels: 3 for RGB",
        )
        parser.add_argument(
            "--ngf",
            type=int,
            default=64,
            help="Number of feature maps in the last convolutional layer of the generator",
        )
        parser.add_argument(
            "--ndf",
            type=int,
            default=64,
            help="Number of feature maps in the first convolutional layer of the discriminator",
        )
        parser.add_argument(
            "--netD",
            type=str,
            default="basic",
            help="Discriminator architecture [basic | n_layers | pixel]",
        )

        parser.add_argument(
            "--netG",
            type=str,
            default="UnetFusion",
            help="Generator architecture [ UnetFusion | unet_256 | unet_128 ]",
        )

        parser.add_argument(
            "--n_layers_D", type=int, default=3, help="仅当 netD==n_layers 时有效"
        )

        parser.add_argument(
            "--norm",
            type=str,
            default="batch",
            help="Normalization layer [instance | batch | none]",
        )

        parser.add_argument(
            "--init_type",
            type=str,
            default="normal",
            help="Network initialization method [normal | xavier | kaiming | orthogonal]",
        )
        parser.add_argument(
            "--init_gain",
            type=float,
            default=0.02,
            help="Scaling factor for initialization",
        )

        parser.add_argument(
            "--no_dropout", action="store_true", help="If specified, do not use dropout in the generato"
        )

        parser.add_argument(
            "--dataset_mode",
            type=str,
            default="LRP_train",
            help="Dataset loading mode [LRP_train | LRP_test]",
        )
        parser.add_argument(
            "--direction", type=str, default="AtoB", help="AtoB"
        )
        parser.add_argument(
            "--serial_batches",
            action="store_true",
            help="If specified, read data sequentially; otherwise, read randomly",
        )
        parser.add_argument(
            "--num_threads", default=4, type=int, help="Number of threads for data loading"
        )
        parser.add_argument(
            "--batch_size", type=int, default=2, help="Batch size for training"
        )

        parser.add_argument(
            "--load_size", type=int, default=512, help="Scale size when loading images"
        )
        parser.add_argument(
            "--crop_size", type=int, default=512, help="Image crop size"
        )
        parser.add_argument(
            "--syn_crop_size", type=int, default=512, help="Synthetic crop size"
        )

        parser.add_argument(
            "--max_dataset_size",
            type=int,
            default=float("inf"),
            help="Maximum number of samples allowed",
        )

        parser.add_argument(
            "--preprocess",
            type=str,
            default="none",
            help="Preprocessing method [resize_and_crop | crop | none]",
        )
        parser.add_argument(
            "--no_flip",
            action="store_true",
            help="If specified, do not perform random horizontal flips",
        )
        parser.add_argument(
            "--display_winsize",
            type=int,
            default=512,
            help="Visualization window size",
        )


        parser.add_argument(
            "--epoch",
            type=str,
            default="latest",
            help="Which epoch of the model to load? 'latest' for the most recent record",
        )

        parser.add_argument(
            "--load_iter",
            type=int,
            default="0",
            help="Which iteration of the model to load?",
        )

        parser.add_argument(
            "--verbose",
            action="store_true",
            help="If specified, print detailed debugging information",
        )
        parser.add_argument(
            "--suffix",
            default="",
            type=str,
            help="Custom suffix",
        )
        parser.add_argument(
            "--custom_dataset_size",
            type=int,
            default=5191,
            help="Custom number of dataset loop iterations",
        )

        parser.add_argument(
            "--transfer2white",
            action="store_true",
            help="Convert black pixels to white",
        )

        parser.add_argument(
            "--params_path",
            type=str,
            default="./datasets/parameters.txt",
            help="Full absolute path to the physical model parameter file"
        )

        self.initialized = True
        return parser

    def gather_options(self):

        if not self.initialized:
            parser = argparse.ArgumentParser(
                formatter_class=argparse.ArgumentDefaultsHelpFormatter
            )
            parser = self.initialize(parser)

        opt, _ = parser.parse_known_args()


        model_name = opt.model
        model_option_setter = models.get_option_setter(model_name)
        parser = model_option_setter(parser, self.isTrain)
        opt, _ = parser.parse_known_args()

        dataset_name = opt.dataset_mode
        dataset_option_setter = data.get_option_setter(dataset_name)
        parser = dataset_option_setter(parser, self.isTrain)

        self.parser = parser
        return parser.parse_args()

    def print_options(self, opt):

        message = ""
        message += "----------------- Options ---------------\n"
        for k, v in sorted(vars(opt).items()):
            comment = ""
            default = self.parser.get_default(k)
            if v != default:
                comment = "\t[default: %s]" % str(default)
            message += "{:>25}: {:<30}{}\n".format(str(k), str(v), comment)
        message += "----------------- End -------------------"
        print(message)

        expr_dir = os.path.join(opt.checkpoints_dir, opt.name)
        util.mkdirs(expr_dir)
        file_name = os.path.join(expr_dir, "{}_opt.txt".format(opt.phase))
        with open(file_name, "wt") as opt_file:
            opt_file.write(message)
            opt_file.write("\n")

    def parse(self):

        opt = self.gather_options()
        opt.isTrain = self.isTrain

        if opt.suffix:
            suffix = ("_" + opt.suffix.format(**vars(opt))) if opt.suffix != "" else ""
            opt.name = opt.name + suffix

        self.print_options(opt)

        str_ids = opt.gpu_ids.split(",")
        opt.gpu_ids = []
        for str_id in str_ids:
            id = int(str_id)
            if id >= 0:
                opt.gpu_ids.append(id)
        if len(opt.gpu_ids) > 0:
            torch.cuda.set_device(opt.gpu_ids[0])

        self.opt = opt
        return self.opt