import os
import cv2
import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from src.model import u2net_full
from my_dataset import WormDataset


def calculate_metrics(pred_mask, true_mask, threshold=0.5):
    pred_binary = (pred_mask > threshold).astype(np.float32)
    true_binary = (true_mask > 0).astype(np.float32)

    accuracy = np.mean(pred_binary == true_binary)

    intersection = np.sum(pred_binary * true_binary)
    union = np.sum(pred_binary) + np.sum(true_binary) - intersection

    iou = intersection / union if union > 0 else 0.0

    return accuracy, iou


def visualize_results(image, true_mask, pred_mask, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Ground truth mask
    axes[1].imshow(true_mask, cmap='gray')
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')

    # Predicted mask
    axes[2].imshow(pred_mask, cmap='gray')
    axes[2].set_title('Prediction')
    axes[2].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()

    plt.close()


class TestTransform:
    """Data preprocessing for testing"""

    def __init__(self, img_size=900):
        self.img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(img_size),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])
        self.img_size = img_size

    def __call__(self, image, mask):
        # Preprocess image
        image_tensor = self.img_transform(image)

        # Preprocess mask
        mask_tensor = torch.from_numpy(mask).float() / 255.0

        return image_tensor, mask_tensor


def test_model(model_path, data_root, output_dir="test_results", device="cuda", threshold=0.5):
    """
    Test model and calculate evaluation metrics

    Args:
        model_path: Path to model weights
        data_root: Dataset root directory
        output_dir: Output directory for results
        device: Computing device
        threshold: Binary threshold
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Set device
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    model = u2net_full()
    weights = torch.load(model_path, map_location=device)
    if "model" in weights:
        model.load_state_dict(weights["model"])
    else:
        model.load_state_dict(weights)
    model.to(device)
    model.eval()

    # Create dataset and dataloader
    test_transform = TestTransform(img_size=900)
    test_dataset = WormDataset(data_root, train=False, transforms=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    print(f"Test dataset size: {len(test_dataset)}")

    # Accumulate evaluation metrics
    total_accuracy = 0.0
    total_iou = 0.0

    # Store detailed results
    results = []

    # Testing loop
    with torch.no_grad():
        for idx, (image, mask) in enumerate(tqdm(test_loader, desc="Testing")):
            # Get original size
            img_path = test_dataset.images_path[idx]
            original_img = cv2.imread(img_path)
            h, w = original_img.shape[:2]

            # Move to device
            image = image.to(device)

            # Forward pass
            pred = model(image)
            pred = torch.squeeze(pred).cpu().numpy()  # [1, 1, H, W] -> [H, W]

            # Resize prediction to original size
            pred_resized = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)

            # Get original size ground truth mask
            mask_path = test_dataset.masks_path[idx]
            original_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            original_mask = original_mask.astype(np.float32) / 255.0

            # Calculate metrics
            accuracy, iou = calculate_metrics(pred_resized, original_mask, threshold)
            total_accuracy += accuracy
            total_iou += iou

            # Save results
            results.append({
                'index': idx,
                'accuracy': accuracy,
                'iou': iou
            })

            # Save visualization results at intervals
            if idx % 10 == 0:
                original_img_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
                save_path = os.path.join(output_dir, f"result_{idx}.png")
                visualize_results(original_img_rgb, original_mask, pred_resized, save_path)

    # Calculate average metrics
    num_samples = len(test_dataset)
    avg_accuracy = total_accuracy / num_samples
    avg_iou = total_iou / num_samples

    print(f"\nTest Results:")
    print(f"Average Accuracy: {avg_accuracy:.4f}")
    print(f"Average IoU: {avg_iou:.4f}")

    # Save detailed results
    results_file = os.path.join(output_dir, "test_results.txt")
    with open(results_file, 'w') as f:
        f.write(f"Test Results Summary\n")
        f.write(f"Average Accuracy: {avg_accuracy:.4f}\n")
        f.write(f"Average IoU: {avg_iou:.4f}\n")
        f.write(f"\nDetailed Results:\n")
        for result in results:
            f.write(f"Sample {result['index']}: Accuracy={result['accuracy']:.4f}, IoU={result['iou']:.4f}\n")

    # Plot metrics distribution
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.hist([r['accuracy'] for r in results], bins=20)
    plt.xlabel('Accuracy')
    plt.ylabel('Frequency')
    plt.title('Accuracy Distribution')

    plt.subplot(1, 2, 2)
    plt.hist([r['iou'] for r in results], bins=20)
    plt.xlabel('IoU')
    plt.ylabel('Frequency')
    plt.title('IoU Distribution')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_distribution.png'))
    plt.close()

    return avg_accuracy, avg_iou, results


def main():
    # Configuration parameters
    model_path = "C:\\Users\\14336\\PycharmProjects\\u2net\\u2net\\save_weights\\model_best.pth"
    data_root = "D:\\WormData\\WormData"  # Dataset root directory containing test folder
    output_dir = "test_results"
    device = "cuda"
    threshold = 0.5

    # Run testing
    avg_accuracy, avg_iou, results = test_model(
        model_path=model_path,
        data_root=data_root,
        output_dir=output_dir,
        device=device,
        threshold=threshold
    )

    print(f"\nTesting completed!")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()