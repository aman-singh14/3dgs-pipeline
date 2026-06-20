"""
eval_metrics.py
Load a trained 3DGS checkpoint and compute PSNR/SSIM/LPIPS on held-out validation frames.
"""

import torch
import json
import argparse 
import pycolmap
import numpy as np
import torchvision.transforms as transforms
from pathlib import Path
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from gsplat import rasterization
from PIL import Image
from torchvision.utils import save_image
import sys
sys.path.insert(0, "/home/aman/gs_project/gsplat/examples")
from datasets.colmap import Dataset, Parser


def load_checkpoint(ckpt_path: Path):
    # TODO: load the .pt file, inspect what keys are in it
    ckpt = torch.load(ckpt_path, map_location="cuda")
    #print("Checkpoint keys:", ckpt.keys())
    return ckpt

def compute_metrics(renders, gt_images):
    psnr = PeakSignalNoiseRatio(data_range=2).to("cuda")
    ssim = StructuralSimilarityIndexMeasure(data_range=2).to("cuda")
    lpips = LearnedPerceptualImagePatchSimilarity().to("cuda")

    results = {
        "psnr": psnr(renders, gt_images).item(),
        "ssim": ssim(renders, gt_images).item(),
        "lpips": lpips(renders, gt_images).item()
    }
    return results


parser = Parser(
    data_dir="/home/aman/gs_project/plant",
    factor=1,
    normalize=True,
    test_every=8
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    args = parser.parse_args()

    ckpt = load_checkpoint(args.ckpt)
    # TODO: render held-out frames using gsplat's renderer
    sh_colors = torch.cat([ckpt['splats']['sh0'], ckpt['splats']['shN']], dim=1)
    reconstruction = pycolmap.Reconstruction("/home/aman/gs_project/plant/sparse/0")
    camera = reconstruction.cameras[1]
    k = np.array([[camera.params[0], 0, camera.params[1]], [0, camera.params[0], camera.params[2]], [0, 0, 1]])
    K_tensor = torch.from_numpy(k).float().cuda().unsqueeze(0)
    psnr_total = 0
    ssim_total = 0
    lpips_total = 0
    for image_id, image in reconstruction.images.items():
        cam_from_world = image.cam_from_world
        matrix34 = cam_from_world.matrix()
        matrix44 = np.eye(4)
        matrix44[:3, :] = matrix34
        viewmat_tensor = torch.from_numpy(matrix44).float().cuda().unsqueeze(0)
        # print(viewmat_tensor.shape)
        render, alphas, meta = rasterization(
            means=ckpt['splats']['means'], scales=torch.exp(ckpt['splats']['scales']), opacities=torch.sigmoid(ckpt['splats']['opacities']), quats=ckpt['splats']['quats'], 
            colors=sh_colors, sh_degree=3, viewmats=viewmat_tensor, Ks = K_tensor, width =camera.width, height=camera.height
        )
        render = render.permute(0, 3, 1, 2).clamp(0, 1)  
        gt_path = "/home/aman/gs_project/plant/images/" + image.name
        with Image.open(gt_path) as img:
            transform = transforms.Compose([transforms.ToTensor()])
            gt_image = transform(img).unsqueeze(0).cuda()
            # print(gt_image.shape)
                        
            metrics = compute_metrics(render, gt_image)
            psnr_total += metrics["psnr"]
            ssim_total += metrics["ssim"]
            lpips_total += metrics["lpips"]
        
        print(image.name)
        print(gt_path) 
        print(gt_image.shape, render.shape)
        save_image(render, "/home/aman/3dgs-pipeline/results/test_render.png")
        save_image(gt_image, "/home/aman/3dgs-pipeline/results/test_gt.png")
        
    
    size = len(reconstruction.images)
    psnr_avg = psnr_total / size
    ssim_avg = ssim_total / size
    lpips_avg = lpips_total / size

    results = {
        "psnr": psnr_avg,
        "ssim": ssim_avg,
        "lpips": lpips_avg
    }   

    print(results)
                    
    # TODO: call compute_metrics, save to args.out