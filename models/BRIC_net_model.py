
import torch

from . import networks
from .base_model import BaseModel


class BRICnetModel(BaseModel):
    """
    This class implements BRIC_Net, a shadow removal model based on a symmetric dual-stream interaction architecture.
    """

    @staticmethod
    def modify_commandline_options(parser, is_train=True):

        if is_train:
            parser.add_argument("--lambda_L1", type=float, default=80.0, help="Weight for the global L1 reconstruction loss.")
            parser.add_argument("--lambda_VGG", type=float, default=7.0, help="Weight for the VGG perceptual loss.")
            parser.add_argument("--lambda_Color", type=float, default=200.0, help="Weight for the color ratio loss.")
            parser.add_argument("--lambda_AuxL", type=float, default=40.0,
                                help="Weight for the auxiliary L-channel reconstruction loss.")
        return parser

    def __init__(self, opt):

        super().__init__(opt)

        self.loss_names = [
            "G", "G_Syn_L1", "G_Syn_VGG", "G_Syn_Color", "G_Aux_L1"
        ]

        self.visual_names = [
            "Syn_shadow",
            "Syn_HEI",
            "out_Synshadowfree",
            "out_L_Aux",
            "Syn_shadowfree",
            "Syn_shadowfree_L",
            "Syn_mask",
            "Syn_edge"
        ]

        self.model_names = ["G"]

        self.netG = networks.define_G(
            opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm, not opt.no_dropout, opt.init_type, opt.init_gain,
            self.gpu_ids
        )

        if self.isTrain:
            self.criterionL1 = torch.nn.L1Loss()
            self.criterionColor = networks.ColorRatioLoss().to(self.device)
            self.criterionVGG = networks.VGGLoss(self.gpu_ids)
            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)

    def set_input(self, input):
        self.Syn_shadow = input["umbra"].to(self.device)
        self.Syn_shadowfree = input["shadowfree"].to(self.device)
        self.Syn_HEI = input["de"].to(self.device)
        self.Syn_mask = input["umbra_mask"].to(self.device)
        self.Syn_edge = input["edge_mask"].to(self.device)
        self.image_paths = input["A_paths"]


        self.Syn_shadowfree_L = input["shadowfree_L"].to(self.device)

    def forward(self):

        self.out_Synshadowfree, self.out_L_Aux = self.netG(
            self.Syn_shadow, self.Syn_HEI, self.Syn_mask, self.Syn_edge
        )

    def backward_G(self):

        self.loss_G_Syn_L1 = self.criterionL1(self.out_Synshadowfree, self.Syn_shadowfree) * self.opt.lambda_L1
        self.loss_G_Aux_L1 = self.criterionL1(self.out_L_Aux, self.Syn_shadowfree_L) * self.opt.lambda_AuxL
        self.loss_G_Syn_VGG = self.criterionVGG(self.out_Synshadowfree, self.Syn_shadowfree) * self.opt.lambda_VGG
        self.loss_G_Syn_Color = self.criterionColor(self.out_Synshadowfree, self.Syn_shadowfree) * self.opt.lambda_Color

        self.loss_G = (self.loss_G_Syn_L1 +
                       self.loss_G_Syn_VGG +
                       self.loss_G_Syn_Color +
                       self.loss_G_Aux_L1)

        self.loss_G.backward()

    def optimize_parameters(self):

        self.forward()
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()