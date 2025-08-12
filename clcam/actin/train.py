import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
from torchvision import transforms, models
from PIL import Image, ImageEnhance, ImageFilter
import matplotlib.pyplot as plt
from collections import Counter
from tqdm import tqdm
import json
from datetime import datetime
import random
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""

    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MixUp:
    """MixUp data augmentation"""

    def __init__(self, alpha=0.2):
        self.alpha = alpha

    def __call__(self, batch):
        images, labels = batch
        batch_size = images.size(0)

        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1

        index = torch.randperm(batch_size).to(images.device)
        mixed_images = lam * images + (1 - lam) * images[index]

        labels_a, labels_b = labels, labels[index]

        return mixed_images, labels_a, labels_b, lam


class EnhancedAugmentation:
    """Enhanced augmentation specifically for microscopy images with very small datasets"""

    def __init__(self, p=0.7):
        self.p = p

    def __call__(self, image):
        # image is a tensor at this point
        if random.random() < self.p:
            # Enhanced Gaussian noise with varying intensities
            if random.random() < 0.4:
                noise_level = random.uniform(0.01, 0.05)
                noise = torch.randn_like(image) * noise_level
                image = torch.clamp(image + noise, 0, 1)

            # Salt and pepper noise
            if random.random() < 0.3:
                mask = torch.rand_like(image) < random.uniform(0.005, 0.02)
                image[mask] = torch.rand_like(image[mask])

            # Note: Removed transforms that expect PIL images since input is tensor

        return image


class WormDataset(Dataset):
    """Enhanced dataset class for C. elegans aging images with cross-validation support"""

    def __init__(self, root_dir, transform=None, indices=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []
        self.day_to_label = {'day1': 0, 'day2': 1, 'day4': 2, 'day8': 3}
        self.label_to_day = {v: k for k, v in self.day_to_label.items()}

        # Load all images first
        self._load_images()

        # If indices are provided, filter the dataset
        if indices is not None:
            self.images = [self.images[i] for i in indices]
            self.labels = [self.labels[i] for i in indices]

        # Calculate class weights
        self.class_counts = Counter(self.labels)
        self.class_weights = self._calculate_class_weights()

        if indices is None:
            print(f"Loaded {len(self.images)} images from {root_dir}")
            self._print_distribution()

    def _load_images(self):
        """Load images with better error handling"""
        for day_folder in sorted(os.listdir(self.root_dir)):
            if day_folder.startswith('day') and day_folder in self.day_to_label:
                folder_path = os.path.join(self.root_dir, day_folder)
                if os.path.isdir(folder_path):
                    for file in sorted(os.listdir(folder_path)):
                        if file.lower().endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg')):
                            file_path = os.path.join(folder_path, file)
                            try:
                                test_img = Image.open(file_path)
                                test_img.close()
                                self.images.append(file_path)
                                self.labels.append(self.day_to_label[day_folder])
                            except Exception as e:
                                print(f"Warning: Could not load {file_path}: {e}")

    def _calculate_class_weights(self):
        """Calculate weights for class balancing"""
        if not self.labels:
            return None

        labels_array = np.array(self.labels)
        unique_labels = np.unique(labels_array)
        if len(unique_labels) > 1:
            class_weights = compute_class_weight(
                'balanced',
                classes=unique_labels,
                y=labels_array
            )
            # Create a weight tensor for all classes
            weight_tensor = torch.ones(4)  # 4 classes
            for i, label in enumerate(unique_labels):
                weight_tensor[label] = class_weights[i]
            return weight_tensor
        else:
            return torch.ones(4)

    def _print_distribution(self):
        """Print class distribution"""
        print("Class distribution:")
        total = len(self.labels)
        for label in sorted(self.class_counts.keys()):
            count = self.class_counts[label]
            percentage = 100.0 * count / total
            print(f"  {self.label_to_day[label]} (label {label}): {count} images ({percentage:.1f}%)")

    def get_sample_weights(self):
        """Get sample weights for weighted sampling"""
        weights = []
        for label in self.labels:
            weights.append(1.0 / self.class_counts[label])
        return weights

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]
        label = self.labels[idx]

        try:
            image = Image.open(image_path)

            # Enhanced 16-bit to 8-bit conversion
            if image.mode in ['I;16B', 'I', 'F']:
                img_array = np.array(image, dtype=np.float32)

                if img_array.std() > 0:
                    # Use robust statistics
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

            return image, label

        except Exception as e:
            print(f"Error loading {image_path}: {e}")
            # Create a proper dummy image that can pass through all transforms
            if self.transform:
                dummy_image = Image.new('RGB', (256, 256), (0, 0, 0))  # Larger size for resize transforms
                try:
                    dummy_image = self.transform(dummy_image)
                except Exception as transform_error:
                    print(f"Error in transform: {transform_error}")
                    # If transform fails, create a tensor directly
                    dummy_image = torch.zeros(3, 224, 224)
            else:
                dummy_image = Image.new('RGB', (224, 224), (0, 0, 0))
            return dummy_image, label


class ImprovedWormClassifier(nn.Module):
    """Enhanced classifier with attention mechanism"""

    def __init__(self, num_classes=4, dropout_rate=0.5):
        super(ImprovedWormClassifier, self).__init__()

        # Use EfficientNet-B0 as backbone
        self.backbone = models.efficientnet_b0(pretrained=True)
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_features, num_features // 16, 1),
            nn.ReLU(),
            nn.Conv2d(num_features // 16, num_features, 1),
            nn.Sigmoid()
        )

        # Enhanced classifier with more regularization for small datasets
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.8),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.6),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.4),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.backbone.features(x)
        attention = self.channel_attention(features)
        features = features * attention
        features = F.adaptive_avg_pool2d(features, 1)
        features = features.view(features.size(0), -1)
        output = self.classifier(features)
        return output


def create_enhanced_transforms():
    """Create enhanced data transforms for small datasets"""

    # Very aggressive training augmentation for small datasets
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=30),  # Increased rotation
        transforms.RandomAffine(
            degrees=15,
            translate=(0.15, 0.15),
            scale=(0.85, 1.15),
            shear=10
        ),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.2,
            hue=0.1
        ),
        # Add perspective transform
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        # Add Gaussian blur before conversion to tensor
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        # Apply enhanced augmentation after normalization
        EnhancedAugmentation(p=0.4)
    ])

    # Validation transform with light augmentation (TTA simulation)
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Test transform - same as validation but can add TTA later
    test_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform, test_transform


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp loss calculation"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_epoch_with_mixup(model, train_loader, criterion, optimizer, device, scaler=None, use_mixup=True):
    """Enhanced training with MixUp"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    mixup = MixUp(alpha=0.2) if use_mixup else None

    pbar = tqdm(train_loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        # Apply MixUp
        if mixup and random.random() < 0.5:  # Apply MixUp 50% of the time
            mixed_images, labels_a, labels_b, lam = mixup((images, labels))

            optimizer.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(mixed_images)
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(mixed_images)
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                loss.backward()
                optimizer.step()

            # Statistics (approximate for MixUp)
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (lam * (predicted == labels_a).sum().item() +
                        (1 - lam) * (predicted == labels_b).sum().item())

        else:
            # Normal training
            optimizer.zero_grad()

            if scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validation function"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc, all_predictions, all_labels


def test_time_augmentation(model, image, device, n_augmentations=5):
    """Test Time Augmentation for better predictions"""
    model.eval()

    predictions = []

    with torch.no_grad():
        # Original prediction
        outputs = model(image.unsqueeze(0).to(device))
        predictions.append(F.softmax(outputs, dim=1))

        # Simple TTA: horizontal and vertical flips
        # Horizontal flip
        flipped_h = torch.flip(image, [2])  # flip width
        outputs = model(flipped_h.unsqueeze(0).to(device))
        predictions.append(F.softmax(outputs, dim=1))

        # Vertical flip
        flipped_v = torch.flip(image, [1])  # flip height
        outputs = model(flipped_v.unsqueeze(0).to(device))
        predictions.append(F.softmax(outputs, dim=1))

        # Both flips
        flipped_hv = torch.flip(image, [1, 2])
        outputs = model(flipped_hv.unsqueeze(0).to(device))
        predictions.append(F.softmax(outputs, dim=1))

    # Average predictions
    avg_prediction = torch.mean(torch.stack(predictions), dim=0)
    return avg_prediction


def train_fold(train_dataset, val_dataset, fold, config):
    """Train a single fold"""
    print(f"\n{'=' * 60}")
    print(f"Training Fold {fold + 1}")
    print(f"{'=' * 60}")

    # Create data loaders
    train_weights = train_dataset.get_sample_weights()
    train_sampler = WeightedRandomSampler(
        weights=train_weights,
        num_samples=len(train_weights) * 3,  # Oversample for small datasets
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        sampler=train_sampler,
        num_workers=0,  # Set to 0 to avoid issues
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,  # Set to 0 to avoid issues
        pin_memory=True
    )

    # Create model
    model = ImprovedWormClassifier(num_classes=4, dropout_rate=config['dropout_rate'])
    model = model.to(device)

    # Loss function
    if train_dataset.class_weights is not None:
        class_weights = train_dataset.class_weights.to(device)
        criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer and scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.999)
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config['learning_rate'],
        epochs=config['num_epochs'],
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy='cos'
    )

    # Mixed precision
    scaler = torch.cuda.amp.GradScaler() if config['use_mixed_precision'] and device.type == 'cuda' else None

    # Training history
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    best_acc = 0.0
    patience_counter = 0

    # Training loop
    for epoch in range(config['num_epochs']):
        # Train
        train_loss, train_acc = train_epoch_with_mixup(
            model, train_loader, criterion, optimizer, device, scaler, use_mixup=True
        )
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Validate
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # Update learning rate
        scheduler.step()

        # Early stopping
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 10 == 0:
            print(f'Epoch {epoch}: Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%')

        if patience_counter >= config['patience']:
            print(f'Early stopping at epoch {epoch}')
            break

    # Load best model
    model.load_state_dict(best_model_state)

    # Final validation with TTA (optional)
    model.eval()
    final_val_loss, final_val_acc, val_preds, val_labels = validate(model, val_loader, criterion, device)

    print(f'Fold {fold + 1} completed - Best Val Acc: {best_acc:.2f}%')

    return model, best_acc, val_preds, val_labels, train_losses, train_accs, val_losses, val_accs


def cross_validation(data_dir, config):
    """Perform 5-fold cross validation"""
    print("Starting 5-Fold Cross Validation...")

    # Create transforms
    train_transform, val_transform, test_transform = create_enhanced_transforms()

    # Load full dataset
    full_dataset = WormDataset(data_dir, transform=None)
    images = full_dataset.images
    labels = full_dataset.labels

    # Create stratified k-fold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_results = []
    all_val_preds = []
    all_val_labels = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(images, labels)):
        # Create fold datasets
        train_dataset = WormDataset(data_dir, transform=train_transform, indices=train_idx)
        val_dataset = WormDataset(data_dir, transform=val_transform, indices=val_idx)

        print(f"\nFold {fold + 1} - Train: {len(train_dataset)}, Val: {len(val_dataset)}")

        # Train fold
        model, best_acc, val_preds, val_labels, train_losses, train_accs, val_losses, val_accs = train_fold(
            train_dataset, val_dataset, fold, config
        )

        fold_results.append({
            'fold': fold + 1,
            'best_acc': best_acc,
            'model_state': model.state_dict().copy(),
            'train_losses': train_losses,
            'train_accs': train_accs,
            'val_losses': val_losses,
            'val_accs': val_accs
        })

        all_val_preds.extend(val_preds)
        all_val_labels.extend(val_labels)

        # Save fold model
        torch.save(model.state_dict(), os.path.join(config['save_dir'], f'fold_{fold + 1}_best_model.pth'))

    # Calculate overall CV performance
    cv_accs = [result['best_acc'] for result in fold_results]
    mean_acc = np.mean(cv_accs)
    std_acc = np.std(cv_accs)

    print(f"\n{'=' * 60}")
    print("Cross Validation Results:")
    print(f"{'=' * 60}")
    for i, acc in enumerate(cv_accs):
        print(f"Fold {i + 1}: {acc:.2f}%")
    print(f"Mean CV Accuracy: {mean_acc:.2f} ± {std_acc:.2f}%")

    # Generate classification report
    label_to_day = {0: 'day1', 1: 'day2', 2: 'day4', 3: 'day8'}
    target_names = [label_to_day[i] for i in range(4)]

    print("\nOverall Classification Report:")
    print(classification_report(all_val_labels, all_val_preds, target_names=target_names))

    # Plot confusion matrix
    cm = confusion_matrix(all_val_labels, all_val_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Cross-Validation Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(config['save_dir'], 'cv_confusion_matrix.png'), dpi=300)
    plt.close()

    return fold_results, mean_acc, std_acc


def test_ensemble(fold_results, test_dir, config):
    """Test ensemble of all folds on test set"""
    print(f"\n{'=' * 60}")
    print("Testing Ensemble on Test Set")
    print(f"{'=' * 60}")

    # Create test dataset
    _, _, test_transform = create_enhanced_transforms()
    test_dataset = WormDataset(test_dir, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,  # Set to 0 to avoid issues
        pin_memory=True
    )

    print(f"Test set size: {len(test_dataset)} images")
    test_dataset._print_distribution()

    # Load all fold models
    models = []
    for fold_result in fold_results:
        model = ImprovedWormClassifier(num_classes=4, dropout_rate=config['dropout_rate'])
        model.load_state_dict(fold_result['model_state'])
        model = model.to(device)
        model.eval()
        models.append(model)

    # Test with ensemble
    all_predictions = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc='Testing'):
            images, labels = images.to(device), labels.to(device)

            # Get predictions from all models
            ensemble_outputs = []
            for model in models:
                outputs = model(images)
                ensemble_outputs.append(F.softmax(outputs, dim=1))

            # Average ensemble predictions
            avg_outputs = torch.mean(torch.stack(ensemble_outputs), dim=0)
            _, predicted = torch.max(avg_outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = 100. * correct / total

    print(f"\nTest Set Results:")
    print(f"Ensemble Accuracy: {test_acc:.2f}%")

    # Generate detailed classification report
    label_to_day = {0: 'day1', 1: 'day2', 2: 'day4', 3: 'day8'}
    target_names = [label_to_day[i] for i in range(4)]

    print("\nTest Set Classification Report:")
    print(classification_report(all_labels, all_predictions, target_names=target_names))

    # Plot test confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Test Set Confusion Matrix (Accuracy: {test_acc:.2f}%)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(config['save_dir'], 'test_confusion_matrix.png'), dpi=300)
    plt.close()

    return test_acc, all_predictions, all_labels


def plot_cv_results(fold_results, config):
    """Plot cross-validation training curves"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Plot individual fold results
    for i, result in enumerate(fold_results):
        row = i // 3
        col = i % 3

        if i < 5:  # We have 5 folds
            ax = axes[row, col]
            epochs = range(1, len(result['train_accs']) + 1)

            ax.plot(epochs, result['train_accs'], 'b-', label='Train Acc', alpha=0.7)
            ax.plot(epochs, result['val_accs'], 'r-', label='Val Acc', alpha=0.7)
            ax.set_title(f"Fold {result['fold']} (Best: {result['best_acc']:.1f}%)")
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Accuracy (%)')
            ax.legend()
            ax.grid(True, alpha=0.3)

    # Remove empty subplot
    if len(fold_results) < 6:
        axes[1, 2].remove()

    plt.tight_layout()
    plt.savefig(os.path.join(config['save_dir'], 'cv_training_curves.png'), dpi=300)
    plt.close()


def main():
    """Main function with cross-validation and testing"""
    config = {
        'data_dir': './danbaidatas/train',  # This will be used for cross-validation
        'test_dir': './danbaidatas/test',  # This is the final test set
        'batch_size': 8,  # Increased slightly for better batch norm
        'num_epochs': 150,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'num_workers': 2,  # Set to 0 to avoid multiprocessing issues
        'save_dir': './cv_results',
        'dropout_rate': 0.5,
        'patience': 50,
        'use_mixed_precision': True
    }

    # Create save directory
    os.makedirs(config['save_dir'], exist_ok=True)

    # Save config
    with open(os.path.join(config['save_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)

    print("Starting Enhanced Training with 5-Fold Cross Validation")
    print(f"Configuration: {config}")

    # Perform cross-validation
    fold_results, mean_cv_acc, std_cv_acc = cross_validation(config['data_dir'], config)

    # Plot cross-validation results
    plot_cv_results(fold_results, config)

    # Test ensemble on test set
    test_acc, test_preds, test_labels = test_ensemble(fold_results, config['test_dir'], config)

    # Save final results
    final_results = {
        'cv_mean_accuracy': mean_cv_acc,
        'cv_std_accuracy': std_cv_acc,
        'test_accuracy': test_acc,
        'fold_accuracies': [result['best_acc'] for result in fold_results],
        'timestamp': datetime.now().isoformat()
    }

    with open(os.path.join(config['save_dir'], 'final_results.json'), 'w') as f:
        json.dump(final_results, f, indent=4)

    print(f"\n{'=' * 60}")
    print("FINAL RESULTS")
    print(f"{'=' * 60}")
    print(f"Cross-Validation Accuracy: {mean_cv_acc:.2f} ± {std_cv_acc:.2f}%")
    print(f"Test Set Accuracy: {test_acc:.2f}%")
    print(f"Results saved to: {config['save_dir']}")


if __name__ == "__main__":
    main()