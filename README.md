BRIC-Net
Boundary-Reliable Illumination-Color Interaction for Remote Sensing Image Deshadowing
Project README
This project provides instructions for using the code  for shadow removal. Below are the details for pretrained models and running the code.
1. Requirement
Python 3.10
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

```
```bash
pip install -r requirements.txt
```

2. Obtain Pretrained Model Parameters
Download the pretrained model parameters from the following link:
BaiduNetdisk: (https://pan.baidu.com/s/1p2NnmuIJVcXXV32GkWDdyg?pwd=1111) (Access code: 1111)
Download the following files:
`BRICNet\_PRSSSD/best\_net\_G.pth`
`BRICNet\_SRGTA/best\_net\_G.pth`
Steps:
Download the pretrained model files listed above.
Save the downloaded model files to the appropriate paths in the project (refer to the path configurations in the code).

3. Obtain AeroDS Dataset
The AeroDS Dataset can be downloaded from the following GitHub page:
Link: https://github.com/AeroVILab-AHU/AeroDeshadow

Steps:
Download the AeroDS dataset.
Extract the dataset and save it to the appropriate path in the project.
4. Obtain AISD Dataset
The AISD Dataset can be downloaded from the following GitHub page:
Link: https://github.com/RSrscoder/AISD
Steps:
Visit the GitHub page linked above.
Download the AISD dataset and extract it to the appropriate path in the project.
5. Obtain SRGTA Dataset
The SRGTA Dataset can be downloaded from the following GitHub page:
Link: https://github.com/xgd-cj/RMMamba
Steps:
Visit the GitHub page linked above.
Download the SRGTA dataset and extract it to the appropriate path in the project.
6. Test Shadow  Removal
You can directly run the following command to test shadow removal:
```bash
python test\_BRIC\_net.py  --dataroot /data5/yourproject/test/test\_syn  --name BRICNet\_PRSSSD    --model test\_BRIC\_net  --epoch best --preprocess resize\_and\_crop
```
Note
Before running, ensure that the file paths  are correctly configured to point to the pretrained models and datasets.
7. Train BRIC_net Model
To train the BRIC_net model, follow these steps:
Run the following command:
```bash
python train\_BRIC\_net.py --dataroot /data5/25/yourproject/SRGTA/train --name BRICNet\_SRGTA --model BRIC\_net --display\_id 0 --lr 0.0001 --niter 200 --niter\_decay 0 --preprocess resize\_and\_crop --val\_dataroot "\[Fill test path if needed]" --batch\_size 4
```
8. Evaluation
The PSNR, SSIM and RMSE results reported in the paper are calculated using the `matlab` script provided by [other authors' method](https://github.com/zhuyr97/AAAI2022_Unfolding_Network_Shadow_Removal/tree/master/codes). Details refer to `evaluation/measure\_shadow.m`.
The Entropy-S, BRISQUE, and PIQE metrics are computed using built-in MATLAB functions. Refer to the internal file `ES\_B\_P.m` in our code for implementation details.
Citation
Please cite the following paper if you think this project is useful for your work. Thanks.
