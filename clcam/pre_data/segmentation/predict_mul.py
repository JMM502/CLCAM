import os
import time
import cv2
import numpy as np
import torch
from torchvision.transforms import transforms
from src.model import u2net_full
from typing import Union, List

def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()


def brighten_image(image, factor=1.5):
    brightened = np.clip(image * factor, 0, 255).astype(np.uint8)
    return brightened


def process_folder(input_folder, output_folder, model, threshold, device, data_transform):

    img_files = [f for f in os.listdir(input_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]

    for img_file in img_files:
        img_path = os.path.join(input_folder, img_file)
        print(f"Processing {img_file}...")

        try:

            origin_img = cv2.cvtColor(cv2.imread(img_path, flags=cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            h, w = origin_img.shape[:2]


            img = data_transform(origin_img)
            img = torch.unsqueeze(img, 0).to(device)  # [C, H, W] -> [1, C, H, W]

            with torch.no_grad():
                # Perform inference
                t_start = time_synchronized()
                pred = model(img)
                t_end = time_synchronized()
                print(f"Inference time for {img_file}: {t_end - t_start:.4f}s")
                pred = torch.squeeze(pred).to("cpu").numpy()  # [1, 1, H, W] -> [H, W]

                # Resize prediction to original image size
                pred = cv2.resize(pred, dsize=(w, h), interpolation=cv2.INTER_LINEAR)
                pred_mask = np.where(pred > threshold, 1, 0)
                origin_img = np.array(origin_img, dtype=np.uint8)

                # Apply segmentation mask
                seg_img = origin_img * pred_mask[..., None]

                # Brighten the image
                brightened_img = brighten_image(seg_img, factor=1.5)

                # 保存结果
                output_path = os.path.join(output_folder, f"{img_file}")
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                cv2.imwrite(output_path, cv2.cvtColor(brightened_img.astype(np.uint8), cv2.COLOR_RGB2BGR))
                print(f"Saved result to {output_path}")

        except Exception as e:

            print(f"Error processing {img_file}: {e}")
            print(f"Deleting corrupted file: {img_path}")
            os.remove(img_path)


def main():
    weights_path = "C:\\Users\\14336\\PycharmProjects\\u2net\\u2net\\save_weights\\model_best.pth"
    input_folder = "C:\\data\\day3\\val\\long"
    output_folder ="C:\\data\\day\\val\\long"

    threshold = 0.5
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(900),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])

    # Load model
    model = u2net_full()
    weights = torch.load(weights_path, map_location=device)
    if "model" in weights:
        model.load_state_dict(weights["model"])
    else:
        model.load_state_dict(weights)
    model.to(device)
    model.eval()

    process_folder(input_folder, output_folder, model, threshold, device, data_transform)

if __name__ == '__main__':
    main()
