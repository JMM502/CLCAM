import os
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from torchvision.transforms import transforms

from src import u2net_full


def time_synchronized():
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    return time.time()


def brighten_image(image, factor=1.5):

    brightened = np.clip(image * factor, 0, 255).astype(np.uint8)
    return brightened


def main():
    weights_path = r"C:\Users\14336\PycharmProjects\u2net\u2net\save_weights\model_best.pth"
    img_path = r"D:\WormData\WormData\valid\imgs\34_2016-02-29t1023_bf_crop_y768-x1047__png.rf.0e70b37e5f0040539a14bd7e38da9803.jpg"
    threshold = 0.5
    assert os.path.exists(img_path), f"image file {img_path} does not exist."

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize(900),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225))
    ])

    origin_img = cv2.cvtColor(cv2.imread(img_path, flags=cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    h, w = origin_img.shape[:2]
    img = data_transform(origin_img)
    img = torch.unsqueeze(img, 0).to(device)  # [C, H, W] -> [1, C, H, W]

    model = u2net_full()
    weights = torch.load(weights_path, map_location='cpu')
    if "model" in weights:
        model.load_state_dict(weights["model"])
    else:
        model.load_state_dict(weights)
    model.to(device)
    model.eval()

    with torch.no_grad():

        img_height, img_width = img.shape[-2:]
        init_img = torch.zeros((1, 3, img_height, img_width), device=device)
        model(init_img)

        t_start = time_synchronized()
        pred = model(img)
        t_end = time_synchronized()
        print("inference time: {}".format(t_end - t_start))
        pred = torch.squeeze(pred).to("cpu").numpy()  # [1, 1, H, W] -> [H, W]

        pred = cv2.resize(pred, dsize=(w, h), interpolation=cv2.INTER_LINEAR)
        pred_mask = np.where(pred > threshold, 1, 0)
        origin_img = np.array(origin_img, dtype=np.uint8)


        seg_img = origin_img * pred_mask[..., None]


        brightened_img = brighten_image(seg_img, factor=1.5)

        plt.imshow(brightened_img)
        plt.show()


        cv2.imwrite("pred_result_brightenedbest794SE.png", cv2.cvtColor(brightened_img.astype(np.uint8), cv2.COLOR_RGB2BGR))


if __name__ == '__main__':
    main()
