import os
import cv2
import numpy as np
from PIL import Image

from data.base_dataset import BaseDataset, get_params, get_transform
from data.image_folder import make_dataset


class LRPtrainDataset(BaseDataset):

    def __init__(self, opt):

        super().__init__(opt)
        self.dir_A = os.path.join(opt.dataroot, "shadow") #shadow
        self.dir_A_mask = os.path.join(opt.dataroot, "mask") #mask
        self.dir_B = os.path.join(opt.dataroot, "shadowfree") #shadowfree

        self.A_paths = sorted(make_dataset(self.dir_A, opt.max_dataset_size))
        self.A_mask_paths = sorted(make_dataset(self.dir_A_mask, opt.max_dataset_size))
        self.B_paths = sorted(make_dataset(self.dir_B, opt.max_dataset_size))

        self.A_size = len(self.A_paths)

        transform_params = get_params(opt, [opt.load_size, opt.load_size])
        self.transform_RGB = get_transform(opt, transform_params, grayscale=False)
        self.transform_Gray = get_transform(opt, transform_params, grayscale=True)

    def __getitem__(self, index):

        A_path = self.A_paths[index]
        A_mask_path = self.A_mask_paths[index]
        B_path = self.B_paths[index]

        A_img = Image.open(A_path).convert("RGB")
        A_mask_img = Image.open(A_mask_path).convert("L")
        B_img = Image.open(B_path).convert("RGB")

        A_img_np = np.array(A_img)
        A_mask_np = np.array(A_mask_img)
        B_img_np = np.array(B_img)

        DE_L, _ = self.apply_hei_processing_lab(A_img_np, A_mask_np)

        B_lab = cv2.cvtColor(B_img_np, cv2.COLOR_RGB2Lab)
        B_L = B_lab[:, :, 0]

        X2 = (A_mask_np > 127).astype(np.uint8)
        edges = cv2.Canny(X2 * 255, 100, 200)
        edge_zone = cv2.dilate(edges, np.ones((6, 6), np.uint8), iterations=1)
        sd_core_mask = (X2 == 1) & (edge_zone == 0)

        umbra = A_img_np.copy()
        if self.opt.transfer2white:
            umbra[edge_zone > 0] = 0
        else:
            umbra[edge_zone > 0] = 255

        return {
            "de": self.transform_Gray(Image.fromarray(DE_L).convert("L")),
            "umbra": self.transform_RGB(Image.fromarray(umbra)),
            "edge_mask": self.transform_Gray(Image.fromarray(edge_zone.astype(np.uint8))),
            "umbra_mask": self.transform_Gray(Image.fromarray((sd_core_mask.astype(np.uint8) * 255))),
            "shadowfree": self.transform_RGB(B_img),
            "shadowfree_L": self.transform_Gray(Image.fromarray(B_L).convert("L")),
            "A_paths": A_path,
        }

    def __len__(self):
        return self.A_size

    def apply_hei_processing_lab(self, shadow_img, mask):

        X2 = (mask > 127).astype(np.uint8)
        se05 = np.ones((5, 5), np.uint8)
        se10 = np.ones((10, 10), np.uint8)
        sd_stat_source = cv2.erode(X2, se05) & X2
        sh_stat_ref = cv2.dilate(X2, se10) & (~X2).astype(np.uint8)

        edges = cv2.Canny(X2 * 255, 100, 200)
        edge_zone = cv2.dilate(edges, np.ones((6, 6), np.uint8), iterations=1)
        edge_zone_bool = (edge_zone > 0)
        sd_core_mask = (X2 == 1) & (~edge_zone_bool)

        lab = cv2.cvtColor(shadow_img, cv2.COLOR_RGB2Lab)
        L_chan = lab[:, :, 0].copy()
        L_chan_f = L_chan.astype(np.float32)
        out_L = L_chan_f.copy()

        sh_pixels = L_chan[sd_stat_source == 1]
        bg_pixels = L_chan[sh_stat_ref == 1]

        if len(sh_pixels) > 0 and len(bg_pixels) > 0:
            h_sh = self.smooth_histogram(np.histogram(sh_pixels, bins=np.arange(257))[0])
            h_bg = self.smooth_histogram(np.histogram(bg_pixels, bins=np.arange(257))[0])
            c_sh = np.cumsum(h_sh) / (np.sum(h_sh) + 1e-6)
            c_bg = np.cumsum(h_bg) / (np.sum(h_bg) + 1e-6)
            raw_idx = np.argmin(np.abs(c_sh[:, None] - c_bg[None, :]), axis=1)
            lut = self.smooth_lut(np.column_stack((np.arange(256), raw_idx)))
            img_lut = cv2.LUT(L_chan, lut[:, 1].astype(np.uint8)).astype(np.float32)

            m_sh = np.mean(sh_pixels)
            std_sh = np.std(sh_pixels)

            k_95 = 1.96
            s_min = m_sh - k_95 * std_sh
            s_max = m_sh + k_95 * std_sh

            ref_clean = img_lut.copy()
            ref_clean = np.where(L_chan_f > s_max, L_chan_f, ref_clean)
            valid_mask = (L_chan_f >= s_min).astype(np.float32)

            k_size = 11
            sum_val = cv2.boxFilter(ref_clean * valid_mask, cv2.CV_32F, (k_size, k_size))
            sum_count = cv2.boxFilter(valid_mask, cv2.CV_32F, (k_size, k_size))
            ambient_light = sum_val / (sum_count + 1e-6)

            out_L[sd_core_mask] = img_lut[sd_core_mask]
            zone_result = img_lut.copy()
            zone_result = np.where(L_chan_f > s_max, L_chan_f, zone_result)
            zone_result = np.where(L_chan_f < s_min, ambient_light, zone_result)
            out_L[edge_zone_bool] = zone_result[edge_zone_bool]

        out_L_uint8 = np.clip(out_L, 0, 255).astype(np.uint8)
        out_L_blurred = cv2.GaussianBlur(out_L_uint8, (3, 3), 0)
        edge_alpha = cv2.GaussianBlur(edge_zone.astype(np.float32), (5, 5), 0) / 255.0
        final_L = out_L_blurred * edge_alpha + out_L_uint8 * (1.0 - edge_alpha)
        final_L = np.clip(final_L, 0, 255).astype(np.uint8)

        lab_out = lab.copy()
        lab_out[:, :, 0] = final_L
        final_rgb = cv2.cvtColor(lab_out, cv2.COLOR_Lab2RGB)

        return final_L, final_rgb

    def smooth_histogram(self, hist, kernel_size=5):
        smoothed_hist = np.copy(hist)
        for i in range(kernel_size, len(hist) - kernel_size):
            smoothed_hist[i] = np.mean(hist[i - kernel_size: i + kernel_size])
        return smoothed_hist

    def smooth_lut(self, lut, kernel_size=5):
        smoothed_lut = np.copy(lut[:, 1])
        for i in range(kernel_size, len(lut) - kernel_size):
            smoothed_lut[i] = np.mean(lut[i - kernel_size: i + kernel_size, 1])
        lut[:, 1] = smoothed_lut
        return lut