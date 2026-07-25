# Python
from . import networks
from .base_model import BaseModel


class TestBRICnetModel(BaseModel):
    """
    This class implements the test model for BRIC-Net.
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):

        assert not is_train, "TestBRICnetModel cannot be used during training time."
        parser.set_defaults(dataset_mode="LRP_test")
        parser.add_argument(
            "--model_suffix",
            type=str,
            default="",
            help="In checkpoints_dir, [epoch]_net_G[model_suffix].pth will be loaded as the generator.",
        )
        return parser

    def __init__(self, opt):

        assert not opt.isTrain
        super().__init__(opt)
        self.loss_names = []
        self.visual_names = ["fake"]
        self.model_names = ["G"]
        self.netG = networks.define_G(
            opt.input_nc,
            opt.output_nc,
            opt.ngf,
            opt.netG,
            opt.norm,
            not opt.no_dropout,
            opt.init_type,
            opt.init_gain,
            self.gpu_ids,
        )

    def set_input(self, input):

        self.shadow = input["umbra"].to(self.device)
        self.HEI = input["de"].to(self.device)
        self.mask = input["umbra_mask"].to(self.device)
        self.edge = input["edge_mask"].to(self.device)
        self.image_paths = input["A_paths"]

    def forward(self):
        self.fake, self.fake_L = self.netG(self.shadow, self.HEI, self.mask, self.edge)

    def optimize_parameters(self):
        pass