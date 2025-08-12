import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime
import random
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)


class AdvancedAugmentation:
    """Advanced augmentation specifically for microscopy images"""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, image):
        if random.random() < self.p:
            # Gaussian noise
            if random.random() < 0.3:
                noise = torch.randn_like(image) * 0.02
                image = torch.clamp(image + noise, 0, 1)

            # Salt and pepper noise
            if random.random() < 0.2:
                mask = torch.rand_like(image) < 0.01
                image[mask] = torch.rand_like(image[mask])

        return image


class WormRegressionDataset(Dataset):
    """Dataset class for C. elegans aging regression"""

    def __init__(self, image_paths, targets, transform=None, augment=False):
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform
        self.augment = augment

        print(f"Loaded {len(self.image_paths)} images")
        self._print_distribution()

    def _print_distribution(self):
        """Print target value distribution"""
        print("Target value distribution:")
        target_counts = {}
        for target in self.targets:
            target_counts[target] = target_counts.get(target, 0) + 1

        total = len(self.targets)
        for day_value in sorted(target_counts.keys()):
            count = target_counts[day_value]
            percentage = 100.0 * count / total
            print(f"  Day {int(day_value)}: {count} images ({percentage:.1f}%)")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        target = self.targets[idx]

        try:
            # Read image with better error handling
            image = Image.open(image_path)

            # Enhanced 16-bit to 8-bit conversion
            if image.mode in ['I;16B', 'I', 'F']:
                img_array = np.array(image, dtype=np.float32)

                # More robust normalization
                if img_array.std() > 0:
                    # Use robust statistics
                    p1, p99 = np.percentile(img_array[img_array > 0], [1, 99]) if np.any(img_array > 0) else (
                        img_array.min(), img_array.max())

                    # Clip and normalize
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

            return image, torch.tensor(target, dtype=torch.float32)

        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Return a black image as fallback
            dummy_image = Image.new('RGB', (224, 224), (0, 0, 0))
            if self.transform:
                dummy_image = self.transform(dummy_image)
            return dummy_image, torch.tensor(target, dtype=torch.float32)


class ImprovedWormRegressor(nn.Module):
    """Enhanced regressor with attention mechanism for age prediction"""

    def __init__(self, dropout_rate=0.3):
        super(ImprovedWormRegressor, self).__init__()

        # Use EfficientNet-B0 as backbone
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

            nn.Linear(128, 1)  # Regression output, single value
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
        return output.squeeze(-1)  # Remove last dimension, return shape [batch_size]


def load_dataset_from_folder(root_dir):
    """Load dataset from folder structure and return image paths and targets"""
    images = []
    targets = []
    day_to_value = {'day0': 0.0, 'day2': 2.0, 'day4': 4.0, 'day6': 6.0,
                    'day8': 8.0, 'day10': 10.0, 'day12': 12.0}

    # Load all images
    for day_folder in sorted(os.listdir(root_dir)):
        if day_folder.startswith('day') and day_folder in day_to_value:
            folder_path = os.path.join(root_dir, day_folder)
            if os.path.isdir(folder_path):
                for file in sorted(os.listdir(folder_path)):
                    if file.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg')):
                        file_path = os.path.join(folder_path, file)
                        try:
                            # Test if image can be opened
                            test_img = Image.open(file_path)
                            test_img.close()
                            images.append(file_path)
                            targets.append(day_to_value[day_folder])
                        except Exception as e:
                            print(f"Warning: Could not load {file_path}: {e}")

    return images, targets


def create_data_loaders(train_dir, test_dir, batch_size=16, num_workers=4, val_split=0.2):
    """Create train, validation, and test data loaders for regression"""

    # Load training data
    print("Loading training data...")
    train_images, train_targets = load_dataset_from_folder(train_dir)

    if len(train_images) == 0:
        raise ValueError("No training images found!")

    # Split training data into train and validation
    train_imgs, val_imgs, train_tgts, val_tgts = train_test_split(
        train_images, train_targets,
        test_size=val_split,
        random_state=42,
        stratify=train_targets  # Ensure consistent class proportions in validation set
    )

    print(f"Training images: {len(train_imgs)}")
    print(f"Validation images: {len(val_imgs)}")

    # Load test data
    print("Loading test data...")
    test_images, test_targets = load_dataset_from_folder(test_dir)
    print(f"Test images: {len(test_images)}")

    # Enhanced data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        AdvancedAugmentation(p=0.3)
    ])

    # Validation and test transform
    val_test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create datasets
    train_dataset = WormRegressionDataset(train_imgs, train_tgts, transform=train_transform)
    val_dataset = WormRegressionDataset(val_imgs, val_tgts, transform=val_test_transform)
    test_dataset = WormRegressionDataset(test_images, test_targets, transform=val_test_transform)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset


def train_epoch(model, train_loader, criterion, optimizer, device, scaler=None):
    """Enhanced training with mixed precision for regression"""
    model.train()
    running_loss = 0.0
    running_mae = 0.0
    running_rmse = 0.0
    total_samples = 0

    pbar = tqdm(train_loader, desc='Training')
    for images, targets in pbar:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        # Statistics
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size

        # Calculate MAE and RMSE
        with torch.no_grad():
            mae = torch.mean(torch.abs(outputs - targets))
            rmse = torch.sqrt(torch.mean((outputs - targets) ** 2))
            running_mae += mae.item() * batch_size
            running_rmse += rmse.item() * batch_size

        total_samples += batch_size

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'MAE': f'{mae.item():.3f}',
            'RMSE': f'{rmse.item():.3f}'
        })

    epoch_loss = running_loss / total_samples
    epoch_mae = running_mae / total_samples
    epoch_rmse = running_rmse / total_samples

    return epoch_loss, epoch_mae, epoch_rmse


def validate(model, val_loader, criterion, device, phase='Validation'):
    """Enhanced validation with detailed regression metrics"""
    model.eval()
    running_loss = 0.0
    running_mae = 0.0
    running_rmse = 0.0
    total_samples = 0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=phase)
        for images, targets in pbar:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, targets)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size

            # Calculate MAE and RMSE
            mae = torch.mean(torch.abs(outputs - targets))
            rmse = torch.sqrt(torch.mean((outputs - targets) ** 2))
            running_mae += mae.item() * batch_size
            running_rmse += rmse.item() * batch_size

            total_samples += batch_size

            # Store predictions and targets for analysis
            all_predictions.extend(outputs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    epoch_loss = running_loss / total_samples
    epoch_mae = running_mae / total_samples
    epoch_rmse = running_rmse / total_samples

    # Additional analysis
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)

    print(f"\n{phase} Results:")
    print(f"  MAE: {epoch_mae:.3f} days")
    print(f"  RMSE: {epoch_rmse:.3f} days")
    print(f"  Mean prediction: {np.mean(all_predictions):.2f} days")
    print(f"  Mean target: {np.mean(all_targets):.2f} days")
    print(f"  Prediction std: {np.std(all_predictions):.2f} days")
    print(f"  Target std: {np.std(all_targets):.2f} days")

    return epoch_loss, epoch_mae, epoch_rmse


def test_model(model, test_loader, criterion, device, save_dir):
    """Test the model on test set and save detailed results"""
    print("\n" + "=" * 60)
    print("FINAL MODEL TESTING")
    print("=" * 60)

    model.eval()
    running_loss = 0.0
    running_mae = 0.0
    running_rmse = 0.0
    total_samples = 0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing')
        for images, targets in pbar:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, targets)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size

            # Calculate MAE and RMSE
            mae = torch.mean(torch.abs(outputs - targets))
            rmse = torch.sqrt(torch.mean((outputs - targets) ** 2))
            running_mae += mae.item() * batch_size
            running_rmse += rmse.item() * batch_size

            total_samples += batch_size

            # Store predictions and targets for analysis
            all_predictions.extend(outputs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    test_loss = running_loss / total_samples
    test_mae = running_mae / total_samples
    test_rmse = running_rmse / total_samples

    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)

    # Calculate additional metrics
    correlation = np.corrcoef(all_predictions, all_targets)[0, 1]

    # Print detailed results
    print(f"\nFINAL TEST RESULTS:")
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test MAE: {test_mae:.3f} days")
    print(f"  Test RMSE: {test_rmse:.3f} days")
    print(f"  Correlation: {correlation:.4f}")
    print(f"  Mean prediction: {np.mean(all_predictions):.2f} days")
    print(f"  Mean target: {np.mean(all_targets):.2f} days")
    print(f"  Prediction std: {np.std(all_predictions):.2f} days")
    print(f"  Target std: {np.std(all_targets):.2f} days")

    # Save test results
    test_results = {
        'test_loss': float(test_loss),
        'test_mae': float(test_mae),
        'test_rmse': float(test_rmse),
        'correlation': float(correlation),
        'mean_prediction': float(np.mean(all_predictions)),
        'mean_target': float(np.mean(all_targets)),
        'std_prediction': float(np.std(all_predictions)),
        'std_target': float(np.std(all_targets)),
        'predictions': all_predictions.tolist(),
        'targets': all_targets.tolist()
    }

    with open(os.path.join(save_dir, 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=4)

    # Create scatter plot
    plt.figure(figsize=(10, 8))
    plt.scatter(all_targets, all_predictions, alpha=0.6, s=30)
    plt.plot([0, 12], [0, 12], 'r--', lw=2, label='Perfect prediction')
    plt.xlabel('True Age (days)')
    plt.ylabel('Predicted Age (days)')
    plt.title(
        f'Test Set: Predicted vs True Age\nMAE: {test_mae:.3f} days, RMSE: {test_rmse:.3f} days, r: {correlation:.4f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.xlim(0, 12)
    plt.ylim(0, 12)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'test_predictions_scatter.png'), dpi=300, bbox_inches='tight')
    plt.close()

    return test_loss, test_mae, test_rmse


class EarlyStopping:
    """Early stopping for regression (monitoring MAE)"""

    def __init__(self, patience=100, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_mae = float('inf')
        self.counter = 0
        self.best_weights = None

    def __call__(self, val_mae, model):
        if val_mae < self.best_mae - self.min_delta:
            self.best_mae = val_mae
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        return False

    def save_checkpoint(self, model):
        self.best_weights = model.state_dict().copy()


def save_checkpoint(model, optimizer, epoch, best_mae, checkpoint_path):
    """Save model checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_mae': best_mae,
    }, checkpoint_path)


def plot_training_history(train_losses, train_maes, val_losses, val_maes, save_path):
    """Enhanced plotting for regression metrics"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    epochs = range(1, len(train_losses) + 1)

    # Loss plot
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # MAE plot
    ax2.plot(epochs, train_maes, 'b-', label='Train MAE', linewidth=2)
    ax2.plot(epochs, val_maes, 'r-', label='Val MAE', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('MAE (days)')
    ax2.set_title('Training and Validation MAE')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Loss log scale
    ax3.semilogy(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax3.semilogy(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Loss (log scale)')
    ax3.set_title('Training and Validation Loss (Log Scale)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # MAE improvement
    if len(val_maes) > 1:
        best_mae_so_far = [min(val_maes[:i + 1]) for i in range(len(val_maes))]
        ax4.plot(epochs, best_mae_so_far, 'g-', label='Best MAE so far', linewidth=2)
        ax4.plot(epochs, val_maes, 'r--', label='Current Val MAE', alpha=0.7)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('MAE (days)')
        ax4.set_title('Best MAE Progress')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Enhanced main training function for regression"""
    # Enhanced hyperparameters for regression
    config = {
        'train_dir': './yanbudata/train',
        'test_dir': './yanbudata/test',  # Test directory
        'val_split': 0.2,  # Split 20% from training set as validation set
        'batch_size': 8,
        'num_epochs': 300,
        'learning_rate': 0.0005,
        'weight_decay': 1e-3,
        'num_workers': 0,
        'save_dir': './xunlian_regression',
        'dropout_rate': 0.3,
        'patience': 150,
        'use_mixed_precision': True,
        'warmup_epochs': 5,
        'loss_function': 'mae'  # 'mae' or 'mse' or 'huber'
    }

    # Create save directory
    os.makedirs(config['save_dir'], exist_ok=True)

    # Save config
    with open(os.path.join(config['save_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    # Create data loaders
    print("Loading data...")
    train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = create_data_loaders(
        config['train_dir'], config['test_dir'],
        config['batch_size'], config['num_workers'], config['val_split']
    )

    if len(train_dataset) == 0:
        print("Error: No training data found!")
        return

    # Create model
    print("\nCreating regression model...")
    model = ImprovedWormRegressor(dropout_rate=config['dropout_rate'])
    model = model.to(device)

    # Loss function for regression
    if config['loss_function'] == 'mae':
        criterion = nn.L1Loss()  # Mean Absolute Error
        print("Using L1 Loss (MAE)")
    elif config['loss_function'] == 'mse':
        criterion = nn.MSELoss()  # Mean Squared Error
        print("Using MSE Loss")
    elif config['loss_function'] == 'huber':
        criterion = nn.HuberLoss(delta=1.0)  # Huber Loss
        print("Using Huber Loss")
    else:
        criterion = nn.L1Loss()
        print("Using default L1 Loss (MAE)")

    # Enhanced optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999)
    )

    # Learning rate scheduler with warmup
    warmup_scheduler = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=config['warmup_epochs']
    )
    main_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=8, factor=0.5, verbose=True, min_lr=1e-6
    )

    # Mixed precision training
    scaler = torch.cuda.amp.GradScaler() if config['use_mixed_precision'] and device.type == 'cuda' else None

    # Early stopping (based on MAE)
    early_stopping = EarlyStopping(patience=config['patience'], min_delta=0.001)

    # Training history
    train_losses, train_maes, train_rmses = [], [], []
    val_losses, val_maes, val_rmses = [], [], []
    best_mae = float('inf')

    # Training loop
    print("\nStarting regression training...")
    for epoch in range(config['num_epochs']):
        print(f'\nEpoch {epoch + 1}/{config["num_epochs"]}')
        print('-' * 60)

        # Train
        train_loss, train_mae, train_rmse = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        train_losses.append(train_loss)
        train_maes.append(train_mae)
        train_rmses.append(train_rmse)

        # Validate
        val_loss, val_mae, val_rmse = validate(model, val_loader, criterion, device, 'Validation')
        val_losses.append(val_loss)
        val_maes.append(val_mae)
        val_rmses.append(val_rmse)

        # Update learning rate
        if epoch < config['warmup_epochs']:
            warmup_scheduler.step()
        else:
            main_scheduler.step(val_mae)

        # Print epoch results
        current_lr = optimizer.param_groups[0]['lr']
        print(f'\nTrain Loss: {train_loss:.4f}, Train MAE: {train_mae:.3f} days, Train RMSE: {train_rmse:.3f} days')
        print(f'Val Loss: {val_loss:.4f}, Val MAE: {val_mae:.3f} days, Val RMSE: {val_rmse:.3f} days')
        print(f'Learning Rate: {current_lr:.2e}')

        # Save best model (based on MAE)
        if val_mae < best_mae:
            best_mae = val_mae
            save_checkpoint(model, optimizer, epoch, best_mae,
                            os.path.join(config['save_dir'], 'best_model.pth'))
            print(f'New best model saved with MAE: {best_mae:.3f} days')

        # Early stopping check
        if early_stopping(val_mae, model):
            print(f'Early stopping triggered at epoch {epoch + 1}')
            break

        # Save checkpoint every 20 epochs
        if (epoch + 1) % 20 == 0:
            save_checkpoint(model, optimizer, epoch, best_mae,
                            os.path.join(config['save_dir'], f'checkpoint_epoch_{epoch + 1}.pth'))

        # Plot training history
        plot_training_history(train_losses, train_maes, val_losses, val_maes,
                              os.path.join(config['save_dir'], 'training_history.png'))

    print(f'\nTraining completed! Best validation MAE: {best_mae:.3f} days')

    # Save final model
    save_checkpoint(model, optimizer, len(train_losses), best_mae,
                    os.path.join(config['save_dir'], 'final_model.pth'))

    # Save training history
    history = {
        'train_losses': train_losses,
        'train_maes': train_maes,
        'train_rmses': train_rmses,
        'val_losses': val_losses,
        'val_maes': val_maes,
        'val_rmses': val_rmses,
        'best_mae': best_mae
    }

    with open(os.path.join(config['save_dir'], 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=4)

    # Load best model and test on test set
    print("\nLoading best model for testing...")
    checkpoint = torch.load(os.path.join(config['save_dir'], 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])

    # Test on test set
    test_loss, test_mae, test_rmse = test_model(model, test_loader, criterion, device, config['save_dir'])

    print(f'\nFinal Results:')
    print(f'Best Validation MAE: {best_mae:.3f} days')
    print(f'Test MAE: {test_mae:.3f} days')
    print(f'Test RMSE: {test_rmse:.3f} days')


if __name__ == "__main__":
    main()