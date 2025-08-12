import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from sklearn.metrics import mean_absolute_error, mean_squared_error
import seaborn as sns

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


def evaluate_test_set(model, test_loader, save_dir):
    """Comprehensive evaluation of test set"""

    all_predictions = []
    all_targets = []
    all_errors = []
    image_paths = []

    print("Evaluating test set...")

    model.eval()
    with torch.no_grad():
        for batch_idx, (images, targets, paths) in enumerate(tqdm(test_loader)):
            images = images.to(device)

            # Get predictions
            predictions = model(images)

            # Store results
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.numpy())
            image_paths.extend(paths)

            # Calculate errors
            batch_errors = torch.abs(predictions.cpu() - targets).numpy()
            all_errors.extend(batch_errors)

    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_errors = np.array(all_errors)

    # Calculate metrics
    mae = mean_absolute_error(all_targets, all_predictions)
    rmse = np.sqrt(mean_squared_error(all_targets, all_predictions))
    correlation = np.corrcoef(all_predictions, all_targets)[0, 1]

    # Calculate metrics by age group
    age_group_metrics = {}
    unique_ages = np.unique(all_targets)

    for age in unique_ages:
        mask = all_targets == age
        age_predictions = all_predictions[mask]
        age_targets = all_targets[mask]

        age_mae = mean_absolute_error(age_targets, age_predictions)
        age_rmse = np.sqrt(mean_squared_error(age_targets, age_predictions))

        age_group_metrics[age] = {
            'count': len(age_targets),
            'mae': age_mae,
            'rmse': age_rmse,
            'mean_prediction': np.mean(age_predictions),
            'std_prediction': np.std(age_predictions)
        }

    # Print detailed results
    print(f"\n{'=' * 60}")
    print("COMPREHENSIVE TEST SET EVALUATION")
    print(f"{'=' * 60}")
    print(f"Total samples: {len(all_predictions)}")
    print(f"Overall MAE: {mae:.3f} days")
    print(f"Overall RMSE: {rmse:.3f} days")
    print(f"Correlation: {correlation:.4f}")
    print(f"Mean prediction: {np.mean(all_predictions):.2f} days")
    print(f"Mean target: {np.mean(all_targets):.2f} days")
    print(f"Max error: {np.max(all_errors):.2f} days")
    print(f"Min error: {np.min(all_errors):.2f} days")

    print(f"\nPer-age group performance:")
    print(f"{'Age':<5} {'Count':<6} {'MAE':<8} {'RMSE':<8} {'Mean Pred':<10} {'Std Pred':<10}")
    print("-" * 65)
    for age in sorted(unique_ages):
        metrics = age_group_metrics[age]
        print(f"{age:<5.0f} {metrics['count']:<6} {metrics['mae']:<8.3f} {metrics['rmse']:<8.3f} "
              f"{metrics['mean_prediction']:<10.2f} {metrics['std_prediction']:<10.2f}")

    # Create evaluation plots
    create_evaluation_plots(all_predictions, all_targets, all_errors, save_dir, age_group_metrics)

    # Save detailed results
    results = {
        'overall_metrics': {
            'mae': float(mae),
            'rmse': float(rmse),
            'correlation': float(correlation),
            'mean_prediction': float(np.mean(all_predictions)),
            'mean_target': float(np.mean(all_targets)),
            'std_prediction': float(np.std(all_predictions)),
            'std_target': float(np.std(all_targets)),
            'max_error': float(np.max(all_errors)),
            'min_error': float(np.min(all_errors))
        },
        'per_age_metrics': {str(int(age)): metrics for age, metrics in age_group_metrics.items()},
        'predictions': all_predictions.tolist(),
        'targets': all_targets.tolist(),
        'errors': all_errors.tolist(),
        'image_paths': image_paths
    }

    with open(os.path.join(save_dir, 'test_results.json'), 'w') as f:
        json.dump(results, f, indent=4)

    return results


def create_evaluation_plots(predictions, targets, errors, save_dir, age_group_metrics):
    """Create comprehensive evaluation plots"""

    # Set style
    try:
        plt.style.use('seaborn-v0_8')
    except:
        try:
            plt.style.use('seaborn')
        except:
            pass  # Use default style

    # 1. Scatter plot with regression line
    plt.figure(figsize=(12, 10))

    # Main scatter plot
    plt.subplot(2, 2, 1)
    scatter = plt.scatter(targets, predictions, alpha=0.6, s=30, c=errors, cmap='Reds')
    plt.plot([0, 12], [0, 12], 'k--', lw=2, label='Perfect prediction')

    # Add regression line
    z = np.polyfit(targets, predictions, 1)
    p = np.poly1d(z)
    plt.plot(targets, p(targets), "r-", alpha=0.8, label=f'Fit: y={z[0]:.2f}x+{z[1]:.2f}')

    plt.xlabel('True Age (days)')
    plt.ylabel('Predicted Age (days)')
    plt.title('Predicted vs True Age')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.xlim(-0.5, 12.5)
    plt.ylim(-0.5, 12.5)

    # Add colorbar
    cbar = plt.colorbar(scatter)
    cbar.set_label('Absolute Error (days)')

    # 2. Error distribution
    plt.subplot(2, 2, 2)
    plt.hist(errors, bins=20, alpha=0.7, edgecolor='black')
    plt.axvline(np.mean(errors), color='red', linestyle='--', label=f'Mean: {np.mean(errors):.2f}')
    plt.axvline(np.median(errors), color='orange', linestyle='--', label=f'Median: {np.median(errors):.2f}')
    plt.xlabel('Absolute Error (days)')
    plt.ylabel('Frequency')
    plt.title('Error Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 3. Box plot by age group
    plt.subplot(2, 2, 3)
    unique_ages = sorted(age_group_metrics.keys())
    box_data = [predictions[targets == age] for age in unique_ages]

    bp = plt.boxplot(box_data, labels=[f'Day {int(age)}' for age in unique_ages])

    # Add true values as red dots
    for i, age in enumerate(unique_ages):
        plt.plot(i + 1, age, 'ro', markersize=8, label='True age' if i == 0 else "")

    plt.ylabel('Predicted Age (days)')
    plt.xlabel('True Age Group')
    plt.title('Prediction Distribution by Age Group')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    if len(unique_ages) > 0:
        plt.legend()

    # 4. MAE by age group
    plt.subplot(2, 2, 4)
    ages = list(age_group_metrics.keys())
    maes = [age_group_metrics[age]['mae'] for age in ages]

    bars = plt.bar([f'Day {int(age)}' for age in ages], maes, alpha=0.7)
    plt.ylabel('MAE (days)')
    plt.xlabel('Age Group')
    plt.title('MAE by Age Group')
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, mae in zip(bars, maes):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{mae:.2f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'evaluation_plots.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # Additional confusion matrix-style plot
    plt.figure(figsize=(10, 8))
    unique_ages = sorted(np.unique(targets))
    confusion_data = np.zeros((len(unique_ages), len(unique_ages)))

    for i, true_age in enumerate(unique_ages):
        true_mask = targets == true_age
        true_predictions = predictions[true_mask]

        for j, pred_age in enumerate(unique_ages):
            # Count predictions within ±1 day of pred_age
            count = np.sum(np.abs(true_predictions - pred_age) <= 1.0)
            confusion_data[i, j] = count

    # Normalize by row
    row_sums = confusion_data.sum(axis=1, keepdims=True)
    confusion_data_norm = np.divide(confusion_data, row_sums,
                                    out=np.zeros_like(confusion_data),
                                    where=row_sums != 0)

    sns.heatmap(confusion_data_norm,
                xticklabels=[f'Day {int(age)}' for age in unique_ages],
                yticklabels=[f'Day {int(age)}' for age in unique_ages],
                annot=True, fmt='.2f', cmap='Blues')
    plt.title('Prediction Accuracy Matrix\n(Fraction of predictions within ±1 day)')
    plt.xlabel('Predicted Age Range')
    plt.ylabel('True Age')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'accuracy_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main function for model testing"""

    # Configuration
    config = {
        'model_path': './xunlian_regression/best_model.pth',  # Path to trained model
        'test_dir': './yanbudata/test',  # Test data directory
        'save_dir': './test_evaluation_results',  # Output directory
        'batch_size': 32,  # Batch size for testing
        'num_workers': 0,
        'dropout_rate': 0.3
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

    # Evaluate model
    print("Starting model evaluation...")
    results = evaluate_test_set(model, test_loader, config['save_dir'])

    print(f"\nEvaluation complete! Results saved to: {config['save_dir']}")
    print(f"- Evaluation plots: {os.path.join(config['save_dir'], 'evaluation_plots.png')}")
    print(f"- Accuracy matrix: {os.path.join(config['save_dir'], 'accuracy_matrix.png')}")
    print(f"- Detailed results: {os.path.join(config['save_dir'], 'test_results.json')}")


if __name__ == "__main__":
    main()