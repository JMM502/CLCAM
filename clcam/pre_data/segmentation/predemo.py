import os
from ctypes import Union
from typing import List

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import datetime
from tqdm import tqdm
from my_dataset import WormDataset  # Ensure your dataset class is accessible
import transforms as T
from src.model import u2net_full  # Make sure your model is imported properly


# Define the transformation for inference
class SODPresetInfer:
    def __init__(self, base_size: Union[int, List[int]], mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.transforms = T.Compose([
            T.ToTensor(),
            T.Resize(base_size, resize_mask=False),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, img):
        return self.transforms(img)


def load_model(model_path, device):
    # Load the trained model
    model = u2net_full()
    model.to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.eval()  # Set the model to evaluation mode
    return model


def predict_image(model, image, device):
    # Apply the transformation and make predictions
    transformed_image = SODPresetInfer([640, 480])(image).unsqueeze(0).to(device)

    with torch.no_grad():  # No need to track gradients during inference
        output = model(transformed_image)

    # Assuming the output is a single channel mask, you may need to process it
    # For example, threshold the output to create a binary mask
    prediction = output[0][0].cpu().numpy()  # Assuming the output has shape [batch, channels, height, width]
    prediction = (prediction > 0.5).astype(np.uint8)  # Apply thresholding (adjust as needed)

    return prediction


def save_prediction(prediction, output_path):
    # Save the predicted mask as an image
    pred_img = Image.fromarray(prediction * 255)  # Convert to PIL Image and scale
    pred_img.save(output_path)


def process_folder(model, input_folder, output_folder, device):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Iterate over all image files in the folder
    for filename in tqdm(os.listdir(input_folder)):
        img_path = os.path.join(input_folder, filename)
        if img_path.lower().endswith(('.png', '.jpg', '.jpeg')):  # Filter image files
            img = Image.open(img_path).convert('RGB')
            prediction = predict_image(model, img, device)
            output_path = os.path.join(output_folder, f"pred_{filename}")
            save_prediction(prediction, output_path)


def main():
    # Parse arguments or set parameters manually
    input_folder = r"D:\dataset2\seg\train\image"  # Directory with images to predict
    output_folder =  r"D:\dataset2\seg\train\mask"# Directory to save the predictions
    model_path = r"C:\Users\14336\PycharmProjects\US\util\segmentation\save_weights\best.pth"  # Path to the trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    # Load the trained model
    model = load_model(model_path, device)

    # Process the images in the folder
    process_folder(model, input_folder, output_folder, device)
    print("Inference completed!")


if __name__ == '__main__':
    main()
