# BRIC-Net

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Boundary-Reliable Illumination-Color Interaction for Remote Sensing Image Deshadowing

# Project README

This project provides instructions for using the code  for shadow removal. Below are the details for pretrained models and running the code.

## 1. Requirement
* Python 3.10

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

```

```bash
pip install -r requirements.txt
```


## 2. Obtain Pretrained Model Parameters

Download the pretrained model parameters from the following link: 
- BaiduNetdisk: (https://pan.baidu.com/s/1p2NnmuIJVcXXV32GkWDdyg?pwd=1111) (Access code: 1111)
- Google Drive: (https://drive.google.com/file/d/1a2Qu7ewGikfSGVwYadAVmFKLrpslUBHm/view?usp=sharing)

Download the following files:
- `AeroDS/best_net_G.pth`
- `SRGTA/best_net_G.pth`

**Steps**:
1. Download the pretrained model files listed above.
2. Save the downloaded model files to the appropriate paths in the project (refer to the path configurations in the code).


## 3. Obtain AeroDS Dataset

The proposed **AeroDS Dataset** can be downloaded from the following GitHub page:
- **Link**: [https://github.com/AeroVILab-AHU/AeroDeshadow](https://github.com/AeroVILab-AHU/AeroDeshadow)


**Steps**:
1. Download the AeroDS dataset.
2. Extract the dataset and save it to the appropriate path in the project.

## 4. Obtain AISD Dataset

The **AISD Dataset** can be downloaded from the following GitHub page:
- **Link**: [https://github.com/RSrscoder/AISD](https://github.com/RSrscoder/AISD)

**Steps**:
1. Visit the GitHub page linked above.
2. Download the AISD dataset and extract it to the appropriate path in the project.

## 5. Obtain SRGTA Dataset

The **SRGTA Dataset** can be downloaded from the following GitHub page:
- **Link**: [https://github.com/xgd-cj/RMMamba](https://github.com/xgd-cj/RMMamba)

**Steps**:
1. Visit the GitHub page linked above.
2. Download the SRGTA dataset and extract it to the appropriate path in the project.

## 6. Test Shadow  Removal

You can directly run the following command to test shadow removal:

```bash
python test_BRIC_net.py  --dataroot /data5/yourproject/test/test_syn  --name BRICNet_PRSSSD    --model test_BRIC_net  --epoch best --preprocess resize_and_crop
```

### Note
Before running, ensure that the file paths  are correctly configured to point to the pretrained models and datasets.

## 7. Train BRIC_net Model
To train the BRIC_net model, follow these steps:

Run the following command:

```bash
python train_BRIC_net.py --dataroot /data5/25/yourproject/SRGTA/train --name BRICNet_SRGTA --model BRIC_net --display_id 0 --lr 0.0001 --niter 200 --niter_decay 0 --preprocess resize_and_crop --val_dataroot "[Fill test path if needed]" --batch_size 4
```

## 8. Evaluation
The PSNR, SSIM and RMSE results reported in the paper are calculated using the `matlab` script provided by \[other authors' method\](https://github.com/zhuyr97/AAAI2022_Unfolding_Network_Shadow_Removal/tree/master/codes). Details refer to `evaluation/measure_shadow.m`.
The Entropy-S, BRISQUE, and PIQE metrics are computed using built-in MATLAB functions. Refer to the internal file `ES_B_P.m` in our code for implementation details.

### Citation
Please cite the following paper if you think this project is useful for your work. Thanks.

## License

Original work in this repository is licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Third-party code, data, and other materials remain subject to their respective licenses. See the [Apache 2.0 license](THIRD-PARTY-APACHE-2.0.txt) for components distributed under those terms.
