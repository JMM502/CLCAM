import os
import time
import random
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import matplotlib.pyplot as plt
import datetime
import json

# Import our custom modules
from dataset import prepare_data_loaders
from model import (
    EnhancedContrastiveWormClassifier,
    EnhancedWormCombinedLoss,
    AdaptiveLossScheduler,
    create_optimizer,
    create_scheduler
)


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch_enhanced(model, train_loader, combined_criterion, optimizer, device, epoch):
    """Enhanced training function with progress tracking."""
    model.train()
    running_loss = 0.0
    running_cls_loss = 0.0
    running_cont_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    total_samples = 0
    contrastive_weights = []

    # Set epoch for loss scheduler
    combined_criterion.set_epoch(epoch)

    for batch in train_loader:
        images, labels = batch
        if images.size(0) == 1:  # Skip single-sample batches for GroupNorm
            continue

        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        # Forward pass with channel-level contrastive-guided attention
        logits, projections = model(images, return_projections=True)

        # Compute adaptive combined loss
        loss, cls_loss, cont_loss, cont_weight = combined_criterion(
            logits, labels, model.contrastive_module, projections
        )

        # Backward pass and optimization
        loss.backward()
        optimizer.step()

        # Compute predictions
        probs = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        preds = (probs > 0.5).astype(int)

        # Accumulate losses and predictions
        running_loss += loss.item() * labels.size(0)
        running_cls_loss += cls_loss.item() * labels.size(0)
        running_cont_loss += cont_loss.item() * labels.size(0)

        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs)
        contrastive_weights.append(cont_weight)
        total_samples += labels.size(0)

    # Compute epoch-level metrics
    if total_samples > 0:
        epoch_loss = running_loss / total_samples
        epoch_cls_loss = running_cls_loss / total_samples
        epoch_cont_loss = running_cont_loss / total_samples
        avg_cont_weight = np.mean(contrastive_weights)

        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
        epoch_auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
    else:
        epoch_loss = epoch_cls_loss = epoch_cont_loss = float('inf')
        epoch_acc = epoch_precision = epoch_recall = epoch_auc = avg_cont_weight = 0.0

    return epoch_loss, epoch_cls_loss, epoch_cont_loss, epoch_acc, epoch_precision, epoch_recall, epoch_auc, avg_cont_weight


def evaluate_enhanced(model, val_loader, combined_criterion, device, epoch):
    """Enhanced evaluation function."""
    model.eval()
    running_loss = 0.0
    running_cls_loss = 0.0
    running_cont_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    total_samples = 0

    # Set epoch for loss scheduler
    combined_criterion.set_epoch(epoch)

    with torch.no_grad():
        for batch in val_loader:
            images, labels = batch
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            logits, projections = model(images, return_projections=True)

            # Compute loss
            loss, cls_loss, cont_loss, _ = combined_criterion(
                logits, labels, model.contrastive_module, projections
            )

            # Compute predictions
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (probs > 0.5).astype(int)

            # Accumulate results
            running_loss += loss.item() * labels.size(0)
            running_cls_loss += cls_loss.item() * labels.size(0)
            running_cont_loss += cont_loss.item() * labels.size(0)

            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)
            total_samples += labels.size(0)

    # Compute metrics
    if total_samples > 0:
        epoch_loss = running_loss / total_samples
        epoch_cls_loss = running_cls_loss / total_samples
        epoch_cont_loss = running_cont_loss / total_samples

        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
        epoch_recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
        epoch_auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
    else:
        epoch_loss = epoch_cls_loss = epoch_cont_loss = float('inf')
        epoch_acc = epoch_precision = epoch_recall = epoch_auc = 0.0

    return epoch_loss, epoch_cls_loss, epoch_cont_loss, epoch_acc, epoch_precision, epoch_recall, epoch_auc


def train_enhanced_model_with_improvements(train_loader, val_loader, device, class_weights,
                                           model_paths=None, max_epochs=200,
                                           loss_strategy='progressive', intermediate_dim=16):
    """
    Comprehensive training pipeline with both channel-level modulation and adaptive loss scheduling.

    Args:
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Computing device
        class_weights: Class balancing weights
        model_paths: Pre-trained model paths (optional)
        max_epochs: Maximum training epochs
        loss_strategy: Loss scheduling strategy ('progressive', 'cosine', 'exponential')
        intermediate_dim: Intermediate dimension for channel modulation

    Returns:
        Trained model with comprehensive logging and analysis
    """

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # Validate data loaders
    if train_loader is None or len(train_loader) == 0:
        print("Error: Training data loader is empty, aborting training")
        model = EnhancedContrastiveWormClassifier(num_classes=2, pretrained=True).to(device)
        return model

    # === ENHANCEMENT 1: Create model with channel-level modulation ===
    model = EnhancedContrastiveWormClassifier(
        num_classes=2,
        pretrained=True,
        intermediate_dim=intermediate_dim
    ).to(device)
    print(f"Created enhanced model with channel-level modulation (intermediate_dim={intermediate_dim})")

    # Try loading pre-trained weights
    pretrained_loaded = False
    if model_paths:
        for model_path in model_paths:
            if os.path.exists(model_path):
                try:
                    model.load_state_dict(torch.load(model_path, map_location=device))
                    print(f"Loaded pre-trained weights: {model_path}")
                    pretrained_loaded = True
                    break
                except Exception as e:
                    print(f" Failed to load {model_path}: {e}")

    # === ENHANCEMENT 2: Create adaptive loss scheduler ===
    loss_scheduler = AdaptiveLossScheduler(max_epochs, strategy=loss_strategy)
    print(f"✓ Created adaptive loss scheduler with '{loss_strategy}' strategy")

    # Create enhanced combined loss with scheduling
    combined_criterion = EnhancedWormCombinedLoss(
        class_weights=class_weights.to(device),
        loss_scheduler=loss_scheduler
    )

    # Training setup
    learning_rate = 5e-5 if pretrained_loaded else 1e-4
    optimizer = create_optimizer(model, lr=learning_rate, weight_decay=1e-5)
    scheduler = create_scheduler(optimizer, T_0=10 if not pretrained_loaded else 5,
                                 T_mult=2, eta_min=1e-6)

    # Logging setup
    log_file = f"enhanced_training_log_{timestamp}.csv"
    columns = [
        "epoch", "train_loss", "train_cls_loss", "train_cont_loss", "train_acc",
        "train_precision", "train_recall", "train_auc", "val_loss", "val_cls_loss",
        "val_cont_loss", "val_acc", "val_precision", "val_recall", "val_auc",
        "contrastive_weight", "learning_rate"
    ]
    df_log = pd.DataFrame(columns=columns)

    # Training tracking
    best_val_auc = 0.0
    best_val_acc = 0.0
    model_save_path = f"best_enhanced_model_{timestamp}.pth"
    training_start_time = time.time()

    print(f"Starting training for {max_epochs} epochs...")
    print(f"   • Learning rate: {learning_rate}")
    print(f"   • Loss strategy: {loss_strategy}")
    print(f"   • Pre-trained: {'Yes' if pretrained_loaded else 'No'}")

    # Main training loop
    for epoch in range(max_epochs):
        epoch_start_time = time.time()

        # Update model training progress
        model.set_training_progress(epoch, max_epochs)

        # Training phase
        train_results = train_one_epoch_enhanced(
            model, train_loader, combined_criterion, optimizer, device, epoch
        )
        train_loss, train_cls_loss, train_cont_loss, train_acc, train_precision, train_recall, train_auc, cont_weight = train_results

        # Validation phase
        if val_loader is not None and len(val_loader) > 0:
            val_results = evaluate_enhanced(
                model, val_loader, combined_criterion, device, epoch
            )
            val_loss, val_cls_loss, val_cont_loss, val_acc, val_precision, val_recall, val_auc = val_results
        else:
            val_loss = val_cls_loss = val_cont_loss = float('inf')
            val_acc = val_precision = val_recall = val_auc = 0.0

        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        epoch_time = time.time() - epoch_start_time

        # Log training progress
        df_log.loc[epoch] = [
            epoch + 1, train_loss, train_cls_loss, train_cont_loss, train_acc,
            train_precision, train_recall, train_auc, val_loss, val_cls_loss,
            val_cont_loss, val_acc, val_precision, val_recall, val_auc,
            cont_weight, current_lr
        ]
        df_log.to_csv(log_file, index=False)

        # Progress reporting
        if (epoch + 1) % 10 == 0 or epoch < 5 or (epoch + 1) == max_epochs:
            print(f"Epoch [{epoch + 1:3d}/{max_epochs}] - "
                  f"Train AUC: {train_auc:.4f}, Val AUC: {val_auc:.4f}, "
                  f"Cont Weight: {cont_weight:.3f}, LR: {current_lr:.6f}, "
                  f"Time: {epoch_time:.1f}s")

        # Model checkpointing
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"  New best model saved! Val AUC: {val_auc:.4f}")

        # Early stopping check (optional)
        if epoch > 50 and val_auc < 0.5:  # Sanity check
            print(f" Warning: Model performance is below random chance, check data/setup")

    # Training completion
    total_training_time = time.time() - training_start_time

    # Load best model
    if os.path.exists(model_save_path):
        model.load_state_dict(torch.load(model_save_path))
        print(f" Loaded best model - Val Accuracy: {best_val_acc:.4f}, AUC: {best_val_auc:.4f}")

    # Generate training analysis visualizations
    print(f"Generating training analysis...")

    try:
        # 1. Loss scheduling visualization
        loss_scheduler.visualize_schedule(f"loss_schedule_{timestamp}.png")

        # 2. Training metrics visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Loss curves
        axes[0, 0].plot(df_log['epoch'], df_log['train_loss'], label='Train Total Loss', alpha=0.8)
        axes[0, 0].plot(df_log['epoch'], df_log['train_cls_loss'], label='Train Classification Loss', alpha=0.8)
        axes[0, 0].plot(df_log['epoch'], df_log['train_cont_loss'], label='Train Contrastive Loss', alpha=0.8)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss Components')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Performance metrics
        axes[0, 1].plot(df_log['epoch'], df_log['train_auc'], label='Train AUC', alpha=0.8)
        axes[0, 1].plot(df_log['epoch'], df_log['val_auc'], label='Validation AUC', alpha=0.8)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('AUC')
        axes[0, 1].set_title('AUC Performance')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Contrastive weight schedule
        axes[1, 0].plot(df_log['epoch'], df_log['contrastive_weight'], 'r-', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Contrastive Weight')
        axes[1, 0].set_title(f'Adaptive Contrastive Weight ({loss_strategy.capitalize()})')
        axes[1, 0].grid(True, alpha=0.3)

        # Learning rate schedule
        axes[1, 1].plot(df_log['epoch'], df_log['learning_rate'], 'g-', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f"enhanced_training_analysis_{timestamp}.png", dpi=300, bbox_inches='tight')
        plt.close()

    except Exception as e:
        print(f"⚠ Warning: Error generating training visualizations - {e}")

    # Training summary
    print(f"\n{'=' * 60}")
    print(f"  🎉 Training Completed Successfully!")
    print(f"{'=' * 60}")
    print(f"Final Results:")
    print(f"Best Validation AUC:     {best_val_auc:.4f}")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print(f"Total Training Time:      {total_training_time / 60:.1f} minutes")
    print(f"Average Time per Epoch:   {total_training_time / max_epochs:.1f} seconds")
    print(f"Generated Files:")
    print(f"Model: {model_save_path}")
    print(f"Training Log: {log_file}")
    print(f"Loss Schedule: loss_schedule_{timestamp}.png")
    print(f"Training Analysis: enhanced_training_analysis_{timestamp}.png")
    print(f"{'=' * 60}")

    return model


def main():
    """Main training function."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n{'=' * 100}")
    print(f"Enhanced C. elegans Lifespan Classification Training")
    print(f"Channel-Level Contrastive-Guided Attention + Adaptive Loss Scheduling")
    print(f"Started: {timestamp}")
    print(f"{'=' * 100}")

    # Set random seed for reproducibility
    set_seed(42)

    # Setup
    base_path = "./"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Computing Device: {device}")

    # Check data directory
    if not os.path.exists(base_path):
        alternative_paths = ["./data", "../day", "../data", "D:/day", "C:/day"]
        found = False
        for alt_path in alternative_paths:
            if os.path.exists(alt_path):
                base_path = alt_path
                print(f"Found alternative data directory: {base_path}")
                found = True
                break

        if not found:
            print("Error: No data directory found. Please check the path and rerun.")
            return

    # Prepare data loaders
    print(f"Preparing data loaders...")
    batch_size = 16
    num_workers = 4
    train_loader, val_loader, test_loader, class_weights = prepare_data_loaders(
        base_path, batch_size=batch_size, num_workers=num_workers
    )

    # Validate data loaders
    if train_loader is None or val_loader is None:
        print(" Error: Data loaders are empty. Please check data paths.")
        return

    # Check for pre-trained models
    print(f"Checking for pre-trained models...")
    model_paths = [
        "best_contrastive_model.pth",
        "best_hybrid_model.pth",
        "best_enhanced_model.pth",
        "best_contrastive_attention_model.pth"
    ]

    model_exists = False
    for path in model_paths:
        if os.path.exists(path):
            print(f"  Found: {path}")
            model_exists = True
        else:
            print(f"  Not found: {path}")

    # Training configuration
    training_config = {
        'max_epochs': 200,
        'loss_strategy': 'progressive',  # 'progressive', 'cosine', 'exponential'
        'intermediate_dim': 16,  # Channel modulation intermediate dimension
        'batch_size': batch_size
    }

    print(f"  Training Configuration:")
    for key, value in training_config.items():
        print(f"   • {key}: {value}")

    try:
        # === MAIN TRAINING PIPELINE ===
        print(f" Starting Enhanced Training Pipeline...")

        model = train_enhanced_model_with_improvements(
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            class_weights=class_weights,
            model_paths=model_paths if model_exists else None,
            max_epochs=training_config['max_epochs'],
            loss_strategy=training_config['loss_strategy'],
            intermediate_dim=training_config['intermediate_dim']
        )

        # Save final model
        final_model_path = f"final_enhanced_contrastive_model_{timestamp}.pth"
        torch.save(model.state_dict(), final_model_path)



        print(f"Final Model saved as: {final_model_path}")
        print(f"Use this model file in test.py for evaluation")
        print(f"{'=' * 100}")

    except Exception as e:
        print(f" Error during training: {e}")
        import traceback
        traceback.print_exc()

        print(f" Attempting recovery with smaller batch size...")

        # Fallback with smaller batch size
        batch_size = 4
        num_workers = 2
        train_loader, val_loader, test_loader, class_weights = prepare_data_loaders(
            base_path, batch_size=batch_size, num_workers=num_workers
        )

        try:
            model = train_enhanced_model_with_improvements(
                train_loader, val_loader, device, class_weights,
                model_paths=model_paths if model_exists else None,
                max_epochs=100,  # Reduced epochs for recovery
                loss_strategy='progressive',
                intermediate_dim=8  # Reduced complexity
            )

            final_model_path = f"final_enhanced_model_recovery_{timestamp}.pth"
            torch.save(model.state_dict(), final_model_path)
            print(f" Recovery successful! Model saved: {final_model_path}")

        except Exception as e2:
            print(f" Recovery also failed: {e2}")
            print("Please check data setup and system requirements.")


if __name__ == "__main__":
    main()