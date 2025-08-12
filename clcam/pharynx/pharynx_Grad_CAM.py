import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm
import json

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class ImprovedWormRegressor(nn.Module):
    """Enhanced regressor with attention mechanism for age prediction"""

    def __init__(self, dropout_rate=0.3):
        super(ImprovedWormRegressor, self).__init__()

        # Use EfficientNet-B0 as backbone
        try:
            # Try new weights API first
            self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        except:
            # Fallback to old API
            self.backbone = models.efficientnet_b0(pretrained=True)

        # Get the number of features
        num_features = self.backbone.classifier[1].in_features

        # Remove the original classifier
        self.backbone.classifier = nn.Identity()

        # Add channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, num_features // 16, 1),
            nn.ReLU(),
            nn.Conv2d(num_features // 16, num_features, 1),
            nn.Sigmoid()
        )

        # Enhanced regressor with residual connections
        self.regressor = nn.Sequential(
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        # Extract features using backbone
        features = self.backbone.features(x)

        # Apply channel attention
        attention = self.channel_attention(features)
        features = features * attention

        # Global average pooling
        features = F.adaptive_avg_pool2d(features, 1)
        features = features.view(features.size(0), -1)

        # Regression output
        output = self.regressor(features)
        return output.squeeze(-1)

    def get_features_and_attention(self, x):
        """Get intermediate features and attention maps for Grad-CAM"""
        features = self.backbone.features(x)
        attention = self.channel_attention(features)
        attended_features = features * attention

        pooled_features = F.adaptive_avg_pool2d(attended_features, 1)
        pooled_features = pooled_features.view(pooled_features.size(0), -1)

        output = self.regressor(pooled_features)

        return features, attention, attended_features, output.squeeze(-1)


class WormRegressionDataset(Dataset):
    """Dataset class for C. elegans aging regression"""

    def __init__(self, image_paths, targets, transform=None):
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        target = self.targets[idx]

        try:
            image = Image.open(image_path)

            # Enhanced 16-bit to 8-bit conversion
            if image.mode in ['I;16B', 'I', 'F']:
                img_array = np.array(image, dtype=np.float32)

                if img_array.std() > 0:
                    p1, p99 = np.percentile(img_array[img_array > 0], [1, 99]) if np.any(img_array > 0) else (
                        img_array.min(), img_array.max())

                    img_array = np.clip(img_array, p1, p99)
                    if p99 > p1:
                        img_array = ((img_array - p1) / (p99 - p1) * 255).astype(np.uint8)
                    else:
                        img_array = np.zeros_like(img_array, dtype=np.uint8)
                else:
                    img_array = np.zeros_like(img_array, dtype=np.uint8)

                image = Image.fromarray(img_array)

            # Convert to RGB
            if image.mode != 'RGB':
                image = image.convert('RGB')

            if self.transform:
                image = self.transform(image)

            return image, torch.tensor(target, dtype=torch.float32), image_path

        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Return a black image as fallback
            dummy_image = Image.new('RGB', (224, 224), (0, 0, 0))
            if self.transform:
                dummy_image = self.transform(dummy_image)
            return dummy_image, torch.tensor(target, dtype=torch.float32), image_path


class GradCAMRegression:
    """Grad-CAM implementation for regression models"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []

        # Register hooks
        self.hooks.append(self.target_layer.register_forward_hook(self.save_activation))
        self.hooks.append(self.target_layer.register_full_backward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_cam(self, input_image, target_value=None):
        """Generate Grad-CAM for regression"""
        # Ensure input requires grad
        input_image = input_image.clone().detach().requires_grad_(True)

        # Keep model in eval mode but enable gradients for parameters
        self.model.eval()

        # Enable gradients for model parameters temporarily
        for param in self.model.parameters():
            param.requires_grad_(True)

        # Forward pass
        model_output = self.model(input_image)

        # If target_value is provided, compute gradients w.r.t target
        # Otherwise, use the model's prediction
        if target_value is not None:
            target_score = -torch.abs(model_output - target_value).sum()
        else:
            target_score = model_output.sum()

        # Clear previous gradients
        self.model.zero_grad()
        if input_image.grad is not None:
            input_image.grad.zero_()

        # Backward pass
        target_score.backward(retain_graph=True)

        # Generate CAM
        if self.gradients is None or self.activations is None:
            print("Warning: No gradients or activations captured")
            return np.zeros((224, 224)), model_output.item()

        gradients = self.gradients
        activations = self.activations

        # Pool gradients across spatial dimensions
        weights = torch.mean(gradients, dim=[2, 3], keepdim=True)

        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=1, keepdim=True)

        # Apply ReLU
        cam = F.relu(cam)

        # Normalize
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze()

        # Normalize to [0, 1]
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.detach().cpu().numpy(), model_output.item()

    def remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self.hooks:
            hook.remove()


def load_dataset_from_folder(root_dir):
    """Load dataset from folder structure"""
    images = []
    targets = []
    day_to_value = {'day0': 0.0, 'day2': 2.0, 'day4': 4.0, 'day6': 6.0,
                    'day8': 8.0, 'day10': 10.0, 'day12': 12.0}

    for day_folder in sorted(os.listdir(root_dir)):
        if day_folder.startswith('day') and day_folder in day_to_value:
            folder_path = os.path.join(root_dir, day_folder)
            if os.path.isdir(folder_path):
                for file in sorted(os.listdir(folder_path)):
                    if file.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg')):
                        file_path = os.path.join(folder_path, file)
                        try:
                            test_img = Image.open(file_path)
                            test_img.close()
                            images.append(file_path)
                            targets.append(day_to_value[day_folder])
                        except Exception as e:
                            print(f"Warning: Could not load {file_path}: {e}")

    return images, targets


def load_model(model_path, dropout_rate=0.3):
    """Load the trained model"""
    model = ImprovedWormRegressor(dropout_rate=dropout_rate)

    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # Fallback for older PyTorch versions
        checkpoint = torch.load(model_path, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Model loaded from {model_path}")
    print(f"Best MAE from training: {checkpoint.get('best_mae', 'N/A')}")

    return model


def visualize_gradcam(original_image, cam, prediction, target, save_path):
    """Create Grad-CAM visualization"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    if isinstance(original_image, torch.Tensor):
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        original_image = original_image.cpu().numpy().transpose(1, 2, 0)
        original_image = original_image * std + mean
        original_image = np.clip(original_image, 0, 1)

    axes[0].imshow(original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # Grad-CAM heatmap
    axes[1].imshow(original_image)
    axes[1].imshow(cam, alpha=0.4, cmap='jet')
    axes[1].set_title('Grad-CAM Overlay')
    axes[1].axis('off')

    # Pure heatmap
    im = axes[2].imshow(cam, cmap='jet')
    axes[2].set_title('Grad-CAM Heatmap')
    axes[2].axis('off')

    # Add colorbar
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    # Add prediction information
    error = abs(prediction - target)
    plt.suptitle(f'True: {target:.1f} days | Predicted: {prediction:.2f} days | Error: {error:.2f} days',
                 fontsize=14)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_gradcam_visualizations(model, test_loader, save_dir):
    """Generate Grad-CAM visualizations organized by days"""

    # Create Grad-CAM object
    target_layer = model.backbone.features[-1]  # Last convolutional layer
    grad_cam = GradCAMRegression(model, target_layer)

    print("Generating Grad-CAM visualizations...")

    # Create main directories for saving results
    gradcam_dir = os.path.join(save_dir, 'gradcam_visualizations')
    os.makedirs(gradcam_dir, exist_ok=True)

    # Create day-specific subdirectories
    day_folders = {}
    day_to_value = {0.0: 'day0', 2.0: 'day2', 4.0: 'day4', 6.0: 'day6',
                    8.0: 'day8', 10.0: 'day10', 12.0: 'day12'}

    for day_value, day_name in day_to_value.items():
        day_folder = os.path.join(gradcam_dir, day_name)
        os.makedirs(day_folder, exist_ok=True)
        day_folders[day_value] = day_folder
        print(f"Created directory: {day_folder}")

    # Counter for each day to organize files
    day_counters = {day: 0 for day in day_to_value.keys()}

    # Statistics
    total_processed = 0
    successful_visualizations = 0

    try:
        for batch_idx, (images, targets, paths) in enumerate(tqdm(test_loader, desc="Processing batches")):
            images = images.to(device)

            for i in range(images.size(0)):
                image = images[i:i + 1]
                target = targets[i].item()
                path = paths[i]

                # Get prediction (without gradients)
                model.eval()
                with torch.no_grad():
                    prediction = model(image).item()

                # Generate Grad-CAM (with gradients)
                try:
                    cam, _ = grad_cam.generate_cam(image)

                    # Determine if we should save this visualization
                    should_save = (
                            total_processed < 100 or  # Save first 100 samples
                            abs(prediction - target) > 1.5 or  # Save high error cases
                            day_counters[target] < 30  # Save at least 30 samples per day
                    )

                    if should_save and target in day_folders:
                        day_counters[target] += 1

                        # Create filename with day counter
                        filename = f"gradcam_{day_counters[target]:03d}_pred{prediction:.1f}_err{abs(prediction - target):.1f}.png"
                        save_path = os.path.join(day_folders[target], filename)

                        # Save visualization
                        visualize_gradcam(images[i], cam, prediction, target, save_path)
                        successful_visualizations += 1

                        # Progress update
                        if successful_visualizations % 25 == 0:
                            print(f"Generated {successful_visualizations} visualizations...")

                    total_processed += 1

                except Exception as e:
                    print(f"Error generating Grad-CAM for sample {total_processed}: {e}")
                    total_processed += 1
                    continue

    finally:
        # Clean up hooks
        grad_cam.remove_hooks()

    # Print summary of saved visualizations
    print(f"\nGrad-CAM visualization summary:")
    print(f"Total samples processed: {total_processed}")
    print(f"Successful visualizations: {successful_visualizations}")
    print(f"\nVisualizations saved by aging stage:")
    total_saved = 0
    for day_value, day_name in day_to_value.items():
        count = day_counters[day_value]
        total_saved += count
        print(f"  {day_name}: {count} visualizations")
    print(f"Total visualizations saved: {total_saved}")

    # Save visualization summary
    summary = {
        'total_processed': total_processed,
        'successful_visualizations': successful_visualizations,
        'visualizations_by_day': {day_to_value[day]: count for day, count in day_counters.items()}
    }

    with open(os.path.join(save_dir, 'gradcam_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    return summary


def main():
    """Main function for Grad-CAM visualization"""

    # Configuration
    config = {
        'model_path': './xunlian_regression/best_model.pth',  # Path to trained model
        'test_dir': './yanbudata/test',  # Test data directory
        'save_dir': './gradcam_visualization_results',  # Output directory
        'batch_size': 1,  # Use batch_size=1 for Grad-CAM
        'num_workers': 0,
        'dropout_rate': 0.3,
        'max_samples_per_day': 50  # Maximum visualizations per day
    }

    # Create output directory
    os.makedirs(config['save_dir'], exist_ok=True)

    # Save config
    with open(os.path.join(config['save_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    # Load model
    print("Loading trained model...")
    model = load_model(config['model_path'], config['dropout_rate'])

    # Prepare test data
    print("Loading test data...")
    test_images, test_targets = load_dataset_from_folder(config['test_dir'])

    if len(test_images) == 0:
        print("Error: No test images found!")
        return

    print(f"Found {len(test_images)} test images")

    # Test transform (same as validation)
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create test dataset and loader
    test_dataset = WormRegressionDataset(test_images, test_targets, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    # Generate Grad-CAM visualizations
    print("Starting Grad-CAM visualization generation...")
    summary = generate_gradcam_visualizations(model, test_loader, config['save_dir'])

    print(f"\nVisualization generation complete!")
    print(f"Results saved to: {config['save_dir']}")
    print(f"\nGenerated directory structure:")
    print(f"  {config['save_dir']}/")
    print(f"  ├── gradcam_visualizations/")
    for day_name in ['day0', 'day2', 'day4', 'day6', 'day8', 'day10', 'day12']:
        count = summary['visualizations_by_day'].get(day_name, 0)
        print(f"  │   ├── {day_name}/ ({count} visualizations)")
    print(f"  ├── gradcam_summary.json")
    print(f"  └── config.json")


if __name__ == "__main__":
    main()