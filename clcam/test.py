import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import json
from tqdm import tqdm

# Import our custom modules
from dataset import prepare_data_loaders
from model import EnhancedContrastiveWormClassifier


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def find_model_files():
    """Find available model files in the current directory."""
    model_patterns = [
        "best_model_acc"
    ]

    found_models = []
    for file in os.listdir("."):
        if file.endswith(".pth"):
            for pattern in model_patterns:
                if pattern in file:
                    found_models.append(file)
                    break

    return found_models


def load_model(model_path, device):
    """Load a trained model from file."""
    try:
        model = EnhancedContrastiveWormClassifier(num_classes=2, pretrained=True).to(device)
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f" Successfully loaded model: {model_path}")
        return model
    except Exception as e:
        print(f" Failed to load model {model_path}: {e}")
        return None


def evaluate_enhanced_model(model, test_loader, device, model_name="Enhanced Contrastive-Guided Attention Model"):
    """Comprehensive evaluation of the enhanced model with detailed analysis."""
    if test_loader is None or len(test_loader) == 0:
        print(f"Warning: {model_name} test data loader is empty, skipping evaluation")
        return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'auc': 0.0}

    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_features = []
    all_projections = []
    all_attention_info = []

    print(f"Evaluating {model_name}...")

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            images, labels = batch
            images, labels = images.to(device), labels.to(device)

            # Get comprehensive outputs
            outputs, features, projections, attention_info = model(
                images, return_features=True, return_projections=True, return_attention=True
            )
            probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = (probs > 0.5).astype(int)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs.tolist())
            all_features.extend(features.cpu().numpy())
            all_projections.extend(projections.cpu().numpy())
            all_attention_info.append(attention_info)

    # Compute evaluation metrics
    try:
        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, average='binary', zero_division=0),
            'recall': recall_score(all_labels, all_preds, average='binary', zero_division=0),
            'auc': roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.5
        }
    except Exception as e:
        print(f"Warning: Error computing metrics - {e}")
        metrics = {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'auc': 0.0}

    # Generate comprehensive visualizations
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    try:
        # 1. ROC Curve
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, label=f'AUC = {metrics["auc"]:.4f}', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        plt.savefig(f"test_roc_curve_{timestamp}.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Enhanced Attention Analysis
        if all_attention_info and all_attention_info[0]['contrastive_guided']:
            print("Analyzing enhanced attention patterns...")

            # Collect channel modulation statistics
            all_channel_mod = []
            all_global_strengths = []

            for info in all_attention_info:
                if info['channel_modulation_weights'] is not None:
                    weights = info['channel_modulation_weights'].cpu().numpy()
                    all_channel_mod.extend(weights.reshape(-1, weights.shape[1]))

                    strength = info['global_modulation_strength'].cpu().numpy()
                    all_global_strengths.append(strength)

            if all_channel_mod:
                all_channel_mod = np.array(all_channel_mod)

                # Create comprehensive attention analysis
                fig, axes = plt.subplots(2, 3, figsize=(18, 12))

                # Channel modulation distribution
                axes[0, 0].hist(all_channel_mod.flatten(), bins=50, alpha=0.7, color='blue')
                axes[0, 0].set_title('Channel Modulation Weight Distribution')
                axes[0, 0].set_xlabel('Modulation Weight')
                axes[0, 0].set_ylabel('Frequency')

                # Class-specific modulation patterns
                long_indices = [i for i, label in enumerate(all_labels) if label == 0]
                short_indices = [i for i, label in enumerate(all_labels) if label == 1]

                if len(long_indices) > 0 and len(short_indices) > 0:
                    long_mod = all_channel_mod[long_indices].mean(axis=0)
                    short_mod = all_channel_mod[short_indices].mean(axis=0)

                    axes[0, 1].plot(long_mod[:100], label='Long-lived', alpha=0.8)
                    axes[0, 1].plot(short_mod[:100], label='Short-lived', alpha=0.8)
                    axes[0, 1].set_title('Class-Specific Channel Modulation (First 100 channels)')
                    axes[0, 1].set_xlabel('Channel Index')
                    axes[0, 1].set_ylabel('Average Modulation Weight')
                    axes[0, 1].legend()
                    axes[0, 1].grid(True, alpha=0.3)

                # Modulation strength vs prediction confidence
                axes[0, 2].scatter(all_global_strengths, all_probs[:len(all_global_strengths)],
                                   alpha=0.6, c=all_labels[:len(all_global_strengths)], cmap='viridis')
                axes[0, 2].set_xlabel('Global Modulation Strength')
                axes[0, 2].set_ylabel('Prediction Probability')
                axes[0, 2].set_title('Modulation Strength vs Prediction Confidence')
                plt.colorbar(axes[0, 2].collections[0], ax=axes[0, 2])

                # Channel activation patterns
                channel_means = np.mean(all_channel_mod, axis=0)
                top_channels = np.argsort(channel_means)[-20:]

                axes[1, 0].bar(range(len(top_channels)), channel_means[top_channels])
                axes[1, 0].set_title('Top 20 Most Modulated Channels')
                axes[1, 0].set_xlabel('Channel Rank')
                axes[1, 0].set_ylabel('Average Modulation Weight')

                # Modulation diversity across samples
                channel_stds = np.std(all_channel_mod, axis=0)
                axes[1, 1].plot(channel_stds[:200])
                axes[1, 1].set_title('Channel Modulation Diversity (First 200 channels)')
                axes[1, 1].set_xlabel('Channel Index')
                axes[1, 1].set_ylabel('Standard Deviation')
                axes[1, 1].grid(True, alpha=0.3)

                # Prediction accuracy by modulation level
                mod_levels = np.mean(all_channel_mod, axis=1)
                correct_preds = (np.array(all_preds[:len(mod_levels)]) == np.array(all_labels[:len(mod_levels)]))

                # Bin by modulation level
                n_bins = 10
                mod_bins = np.linspace(mod_levels.min(), mod_levels.max(), n_bins + 1)
                bin_accuracies = []
                bin_centers = []

                for i in range(n_bins):
                    mask = (mod_levels >= mod_bins[i]) & (mod_levels < mod_bins[i + 1])
                    if mask.sum() > 0:
                        bin_accuracies.append(correct_preds[mask].mean())
                        bin_centers.append((mod_bins[i] + mod_bins[i + 1]) / 2)

                axes[1, 2].plot(bin_centers, bin_accuracies, 'o-', linewidth=2, markersize=6)
                axes[1, 2].set_xlabel('Average Modulation Level')
                axes[1, 2].set_ylabel('Prediction Accuracy')
                axes[1, 2].set_title('Accuracy vs Modulation Level')
                axes[1, 2].grid(True, alpha=0.3)

                plt.tight_layout()
                plt.savefig(f"test_attention_analysis_{timestamp}.png", dpi=300, bbox_inches='tight')
                plt.close()

        # 3. Feature Space Analysis with t-SNE
        if len(all_features) > 2:
            print("Generating feature space visualization...")
            from sklearn.manifold import TSNE

            # Sample for t-SNE if dataset is large
            n_samples = min(1000, len(all_features))
            indices = np.random.choice(len(all_features), n_samples, replace=False)

            features_sample = np.array(all_features)[indices]
            labels_sample = np.array(all_labels)[indices]
            probs_sample = np.array(all_probs)[indices]

            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, n_samples // 4))
            features_2d = tsne.fit_transform(features_sample)

            fig, axes = plt.subplots(1, 2, figsize=(15, 6))

            # Feature space by true labels
            scatter1 = axes[0].scatter(features_2d[:, 0], features_2d[:, 1],
                                       c=labels_sample, cmap='viridis', alpha=0.7, s=30)
            axes[0].set_title('Feature Space by True Labels')
            axes[0].set_xlabel('t-SNE Dimension 1')
            axes[0].set_ylabel('t-SNE Dimension 2')
            plt.colorbar(scatter1, ax=axes[0], label='Label (0=Long, 1=Short)')

            # Feature space by prediction confidence
            scatter2 = axes[1].scatter(features_2d[:, 0], features_2d[:, 1],
                                       c=probs_sample, cmap='RdYlBu', alpha=0.7, s=30)
            axes[1].set_title('Feature Space by Prediction Confidence')
            axes[1].set_xlabel('t-SNE Dimension 1')
            axes[1].set_ylabel('t-SNE Dimension 2')
            plt.colorbar(scatter2, ax=axes[1], label='Prediction Probability')

            plt.tight_layout()
            plt.savefig(f"test_feature_space_{timestamp}.png", dpi=300, bbox_inches='tight')
            plt.close()

        # 4. Confusion Matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(all_labels, all_preds)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Long-lived', 'Short-lived'],
                    yticklabels=['Long-lived', 'Short-lived'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f"test_confusion_matrix_{timestamp}.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 5. Prediction confidence distribution
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.hist([np.array(all_probs)[np.array(all_labels) == 0],
                  np.array(all_probs)[np.array(all_labels) == 1]],
                 bins=20, alpha=0.7, label=['Long-lived', 'Short-lived'])
        plt.xlabel('Prediction Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Confidence by True Label')
        plt.legend()

        plt.subplot(1, 2, 2)
        correct_mask = np.array(all_preds) == np.array(all_labels)
        plt.hist([np.array(all_probs)[correct_mask],
                  np.array(all_probs)[~correct_mask]],
                 bins=20, alpha=0.7, label=['Correct', 'Incorrect'])
        plt.xlabel('Prediction Probability')
        plt.ylabel('Frequency')
        plt.title('Prediction Confidence by Correctness')
        plt.legend()

        plt.tight_layout()
        plt.savefig(f"test_prediction_confidence_{timestamp}.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 6. Save detailed evaluation results
        eval_results = {
            'metrics': metrics,
            'model_name': model_name,
            'enhancement_features': {
                'channel_level_modulation': True,
                'adaptive_loss_scheduling': True,
                'training_progress_awareness': True
            },
            'sample_count': len(all_labels),
            'class_distribution': {
                'long_lifespan': sum(1 for x in all_labels if x == 0),
                'short_lifespan': sum(1 for x in all_labels if x == 1)
            },
            'attention_statistics': {
                'contrastive_guided': all_attention_info[0]['contrastive_guided'] if all_attention_info else False,
                'modulation_type': all_attention_info[0]['modulation_type'] if all_attention_info else 'unknown'
            }
        }

        with open(f"test_evaluation_{timestamp}.json", 'w') as f:
            json.dump(eval_results, f, indent=4)

    except Exception as e:
        print(f"Warning: Error generating visualizations - {e}")

    # Print comprehensive evaluation results
    print(f"\n{'=' * 60}")
    print(f"  {model_name} - Test Results")
    print(f"{'=' * 60}")
    print(f"Performance Metrics:")
    print(f" Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  AUC:       {metrics['auc']:.4f}")

    if all_attention_info and all_attention_info[0]['contrastive_guided']:
        print(f" Enhanced Attention Features:")
        print(f"   ✓ Channel-level modulation: ENABLED")
        print(f"   ✓ Contrastive guidance: ACTIVE")
        print(f"   ✓ Training progress adaptation: ENABLED")

        # Calculate attention statistics
        modulation_weights = []
        global_strengths = []
        for info in all_attention_info:
            if info['channel_modulation_weights'] is not None:
                weights = info['channel_modulation_weights'].cpu().numpy().flatten()
                modulation_weights.extend(weights)
                global_strengths.append(info['global_modulation_strength'].cpu().numpy())

        if modulation_weights:
            print(f"   • Average modulation weight: {np.mean(modulation_weights):.4f}")
            print(f"   • Modulation weight std:     {np.std(modulation_weights):.4f}")
            print(f"   • Modulation range: [{np.min(modulation_weights):.4f}, {np.max(modulation_weights):.4f}]")
            print(f"   • Average global strength:   {np.mean(global_strengths):.4f}")

    print(f"{'=' * 60}")

    return metrics


def test_single_model(model_path, test_loader, device):
    """Test a single model and return results."""
    print(f"Testing model: {model_path}")

    model = load_model(model_path, device)
    if model is None:
        return None

    model_name = os.path.basename(model_path).replace('.pth', '')
    metrics = evaluate_enhanced_model(model, test_loader, device, model_name)

    return {
        'model_path': model_path,
        'model_name': model_name,
        'metrics': metrics
    }


def compare_models(model_results):
    """Compare results from multiple models."""
    if len(model_results) <= 1:
        return


    print(f" MODEL COMPARISON")


    # Create comparison table
    print(f"{'Model Name':<40} {'Accuracy':<10} {'Precision':<11} {'Recall':<8} {'AUC':<8}")
    print(f"{'-' * 80}")

    best_auc = 0
    best_model = None

    for result in model_results:
        if result is None:
            continue

        metrics = result['metrics']
        name = result['model_name'][:37] + "..." if len(result['model_name']) > 40 else result['model_name']

        print(f"{name:<40} {metrics['accuracy']:<10.4f} {metrics['precision']:<11.4f} "
              f"{metrics['recall']:<8.4f} {metrics['auc']:<8.4f}")

        if metrics['auc'] > best_auc:
            best_auc = metrics['auc']
            best_model = result

    if best_model:
        print(f" Best Model: {best_model['model_name']}")
        print(f"   AUC: {best_model['metrics']['auc']:.4f}")

    # Generate comparison visualization
    if len(model_results) > 1:
        try:
            metrics_names = ['accuracy', 'precision', 'recall', 'auc']
            model_names = [r['model_name'][:20] for r in model_results if r is not None]

            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()

            for i, metric in enumerate(metrics_names):
                values = [r['metrics'][metric] for r in model_results if r is not None]

                axes[i].bar(range(len(values)), values, alpha=0.7)
                axes[i].set_title(f'{metric.capitalize()} Comparison')
                axes[i].set_ylabel(metric.capitalize())
                axes[i].set_xticks(range(len(model_names)))
                axes[i].set_xticklabels(model_names, rotation=45, ha='right')
                axes[i].grid(True, alpha=0.3)

                # Add value labels on bars
                for j, v in enumerate(values):
                    axes[i].text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

            plt.tight_layout()
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            plt.savefig(f"model_comparison_{timestamp}.png", dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Warning: Error generating comparison visualization - {e}")


def main():
    """Main testing function."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f" Started: {timestamp}")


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
                print(f" Found alternative data directory: {base_path}")
                found = True
                break

        if not found:
            print(" Error: No data directory found. Please check the path and rerun.")
            return

    # Prepare test data loader
    print(f"Preparing test data loader...")
    batch_size = 16
    num_workers = 4
    _, _, test_loader, _ = prepare_data_loaders(
        base_path, batch_size=batch_size, num_workers=num_workers
    )

    if test_loader is None:
        print("Error: Test data loader is empty. Please check data paths.")
        return

    print(f"Test dataset prepared with {len(test_loader.dataset)} samples")

    # Find available models
    print(f" Searching for trained models...")
    model_files = find_model_files()

    if not model_files:
        print("No trained model files found!")
        print("Please run train.py first to train a model, or place a trained model (.pth file) in this directory.")
        return

    print(f"Found {len(model_files)} model(s):")
    for i, model_file in enumerate(model_files, 1):
        print(f"   {i}. {model_file}")

    # Test models
    model_results = []

    if len(model_files) == 1:
        # Test single model
        result = test_single_model(model_files[0], test_loader, device)
        if result:
            model_results.append(result)
    else:
        # Test multiple models
        print(f" Testing multiple models...")
        for model_file in model_files:
            result = test_single_model(model_file, test_loader, device)
            if result:
                model_results.append(result)

    # Compare models if multiple results
    if len(model_results) > 1:
        compare_models(model_results)

    # Generate summary report
    if model_results:
        if len(model_results) == 1:
            result = model_results[0]
            print(f"Final Test Results for {result['model_name']}:")
            print(f"   Accuracy:  {result['metrics']['accuracy']:.4f}")
            print(f"   AUC:       {result['metrics']['auc']:.4f}")
            print(f"   Precision: {result['metrics']['precision']:.4f}")
            print(f"   Recall:    {result['metrics']['recall']:.4f}")
        else:
            best_result = max(model_results, key=lambda x: x['metrics']['auc'])
            print(f" Best Model Performance ({best_result['model_name']}):")
            print(f" Accuracy:  {best_result['metrics']['accuracy']:.4f}")
            print(f" AUC:       {best_result['metrics']['auc']:.4f}")
            print(f" Precision: {best_result['metrics']['precision']:.4f}")
            print(f" Recall:    {best_result['metrics']['recall']:.4f}")

        print(f"Generated Files:")
        print(f"ROC Curve: test_roc_curve_{timestamp}.png")
        print(f"Attention Analysis: test_attention_analysis_{timestamp}.png")
        print(f"Feature Space: test_feature_space_{timestamp}.png")
        print(f"Confusion Matrix: test_confusion_matrix_{timestamp}.png")
        print(f"Prediction Confidence: test_prediction_confidence_{timestamp}.png")
        print(f"Evaluation Results: test_evaluation_{timestamp}.json")
        if len(model_results) > 1:
            print(f"   • Model Comparison: model_comparison_{timestamp}.png")
    else:
        print("No models could be tested successfully.")


if __name__ == "__main__":
    main()