import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import models
import matplotlib.pyplot as plt
import seaborn as sns


class WormContrastiveLearning(nn.Module):
    """
    Contrastive learning module for C. elegans lifespan classification.

    This module implements supervised contrastive learning to learn
    discriminative representations by pulling similar samples closer
    and pushing dissimilar samples apart in the embedding space.
    """

    def __init__(self, feature_dim=512, projection_dim=128, temperature=0.5):
        super(WormContrastiveLearning, self).__init__()

        # Projection head: maps features to contrastive learning space
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GroupNorm(16, feature_dim // 2),  # GroupNorm for small batch adaptation
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, projection_dim)
        )

        # Temperature parameter controls contrastive learning sensitivity
        self.temperature = temperature

    def forward(self, features):
        """Project features to contrastive learning space."""
        projections = self.projection(features)
        projections = F.normalize(projections, p=2, dim=1)  # L2 normalization
        return projections

    def contrastive_loss(self, projections, labels):
        """
        Compute supervised contrastive loss.

        Args:
            projections (torch.Tensor): Normalized projections [B, projection_dim]
            labels (torch.Tensor): Class labels [B]

        Returns:
            torch.Tensor: Contrastive loss scalar
        """
        batch_size = projections.shape[0]

        # Create positive pair mask: 1 for same class pairs, 0 for different class pairs
        mask = torch.eq(labels.unsqueeze(0), labels.unsqueeze(1)).float()

        # Remove self-comparison (diagonal elements)
        mask = mask - torch.eye(batch_size, device=projections.device)

        # Compute normalized cosine similarity between projections
        similarity = torch.matmul(projections, projections.t()) / self.temperature

        # Compute positive pairs and handle cases with no positive examples
        positive_sum = torch.exp(similarity) * mask
        positive_mask = (mask.sum(1) > 0).float()

        # Compute contrastive loss: -log(Σexp(z_i·z_j+)/Σexp(z_i·z_k))
        denominator = torch.exp(similarity).sum(1) - torch.exp(similarity).diag()
        losses = -torch.log(positive_sum.sum(1) / denominator + 1e-8) * positive_mask

        return losses.sum() / (positive_mask.sum() + 1e-8)


class EnhancedContrastiveAttentionModulator(nn.Module):
    """
    Enhanced contrastive-guided attention modulator with channel-level modulation.

    Key improvements over baseline:
    1. Channel-level modulation instead of scalar modulation
    2. Adaptive modulation strength control
    3. Channel-specific sensitivity parameters

    This represents the core innovation: using contrastive learning features
    to dynamically guide attention mechanisms for sample-specific processing.
    """

    def __init__(self, channels, projection_dim=128, intermediate_dim=16):
        super(EnhancedContrastiveAttentionModulator, self).__init__()

        self.channels = channels
        self.projection_dim = projection_dim
        self.intermediate_dim = intermediate_dim

        # === IMPROVEMENT 1: Channel-Level Modulation Network ===
        # Maps 128-dim contrastive features to channel-specific modulation weights
        self.contrastive_to_channel_attention = nn.Sequential(
            nn.Linear(projection_dim, intermediate_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),  # Light regularization
            nn.Linear(intermediate_dim, channels),
            nn.Sigmoid()  # Ensure weights are in reasonable range
        )

        # === IMPROVEMENT 2: Multi-Level Modulation Strength Control ===
        # Global modulation strength (affects overall modulation degree)
        self.global_modulation_strength = nn.Parameter(torch.tensor(0.5))

        # Channel-level modulation sensitivity (different channels, different sensitivity)
        self.channel_modulation_sensitivity = nn.Parameter(torch.ones(channels) * 0.3)

        # === Base Attention Mechanisms (unchanged) ===
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 16, channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=7, padding=3),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

        # === IMPROVEMENT 3: Adaptive Fusion Strategy ===
        self.adaptive_fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, 2, kernel_size=1),
            nn.Softmax(dim=1)
        )

    def forward(self, features, contrastive_features=None, training_progress=0.0):
        """
        Enhanced forward pass with channel-level modulation.

        Args:
            features: Input feature maps [B, C, H, W]
            contrastive_features: Contrastive learning projections [B, projection_dim]
            training_progress: Training progress [0.0, 1.0] for adaptive control

        Returns:
            enhanced_features: Modulated feature maps
            attention_info: Detailed attention information dictionary
        """
        batch_size, channels, height, width = features.shape

        # === Step 1: Base Attention Computation ===
        channel_weights = self.channel_attention(features)  # [B, C, 1, 1]

        spatial_input = torch.mean(features, dim=1, keepdim=True)
        spatial_weights = self.spatial_attention(spatial_input)  # [B, 1, H, W]

        # Base attention fusion
        channel_attended = features * channel_weights
        spatial_attended = features * spatial_weights

        # Adaptive fusion weights
        fusion_weights = self.adaptive_fusion(features)  # [B, 2, 1, 1]
        base_attended = (fusion_weights[:, 0:1] * channel_attended +
                         fusion_weights[:, 1:2] * spatial_attended)

        # === Step 2: Contrastive-Guided Channel-Level Modulation ===
        if contrastive_features is not None:
            # 2.1 Generate channel-level modulation weights
            channel_modulation_weights = self.contrastive_to_channel_attention(
                contrastive_features
            )  # [B, C]

            # 2.2 Compute adaptive modulation strength
            # Global strength adjusts with training progress
            global_strength = torch.tanh(self.global_modulation_strength)
            progress_factor = 1.0 + training_progress * 0.5  # Slightly enhance later in training
            adaptive_global_strength = global_strength * progress_factor

            # Channel sensitivity
            channel_sensitivity = torch.sigmoid(self.channel_modulation_sensitivity)

            # 2.3 Apply channel-level modulation
            # Reshape weights to match feature map dimensions
            channel_modulation_weights = channel_modulation_weights.view(batch_size, channels, 1, 1)
            channel_sensitivity = channel_sensitivity.view(1, channels, 1, 1)

            # CORE INNOVATION: Channel-level differentiated modulation
            modulated_features = base_attended * (
                    1 + adaptive_global_strength * channel_sensitivity * channel_modulation_weights
            )

            # Record detailed modulation information
            attention_info = {
                'channel_weights': channel_weights,
                'spatial_weights': spatial_weights,
                'fusion_weights': fusion_weights,
                'channel_modulation_weights': channel_modulation_weights,
                'global_modulation_strength': adaptive_global_strength,
                'channel_sensitivity': channel_sensitivity,
                'contrastive_guided': True,
                'training_progress': training_progress,
                'modulation_type': 'channel_level'
            }

        else:
            modulated_features = base_attended
            attention_info = {
                'channel_weights': channel_weights,
                'spatial_weights': spatial_weights,
                'fusion_weights': fusion_weights,
                'channel_modulation_weights': None,
                'global_modulation_strength': None,
                'channel_sensitivity': None,
                'contrastive_guided': False,
                'training_progress': training_progress,
                'modulation_type': 'baseline'
            }

        # === Step 3: Residual Connection and Final Output ===
        # Use smarter residual weighting
        residual_weight = 0.15 + 0.1 * training_progress  # Enhance residual connection later in training
        final_features = modulated_features + residual_weight * features

        return final_features, attention_info

    def get_channel_statistics(self, attention_info_list):
        """
        Analyze channel-level modulation statistics.

        Args:
            attention_info_list: List of attention info dictionaries

        Returns:
            dict: Statistical analysis of channel modulation
        """
        if not attention_info_list or not attention_info_list[0]['contrastive_guided']:
            return None

        # Collect all channel modulation weights
        all_channel_weights = []
        all_global_strengths = []

        for info in attention_info_list:
            if info['channel_modulation_weights'] is not None:
                weights = info['channel_modulation_weights'].cpu().numpy()
                all_channel_weights.append(weights.reshape(-1, self.channels))

                strength = info['global_modulation_strength'].cpu().numpy()
                all_global_strengths.append(strength)

        if not all_channel_weights:
            return None

        all_channel_weights = np.concatenate(all_channel_weights, axis=0)

        stats = {
            'channel_modulation_mean': np.mean(all_channel_weights, axis=0),
            'channel_modulation_std': np.std(all_channel_weights, axis=0),
            'global_strength_mean': np.mean(all_global_strengths),
            'global_strength_std': np.std(all_global_strengths),
            'most_modulated_channels': np.argsort(np.mean(all_channel_weights, axis=0))[-10:],
            'least_modulated_channels': np.argsort(np.mean(all_channel_weights, axis=0))[:10],
            'channel_diversity': np.std(np.mean(all_channel_weights, axis=0)),
            'effective_modulation_range': np.max(all_channel_weights) - np.min(all_channel_weights)
        }

        return stats


class AdaptiveLossScheduler:
    """
    Adaptive loss weight scheduler for contrastive learning.

    Implements curriculum learning strategy:
    - Early stage: High contrastive weight (learn rich sample relationships)
    - Middle stage: Balanced weight (balance contrastive and classification)
    - Late stage: Low contrastive weight (focus on classification optimization)

    This addresses the key challenge of balancing contrastive and classification
    objectives throughout training.
    """

    def __init__(self, total_epochs, strategy='progressive'):
        """
        Initialize the adaptive loss scheduler.

        Args:
            total_epochs (int): Total number of training epochs
            strategy (str): Scheduling strategy ('progressive', 'cosine', 'exponential')
        """
        self.total_epochs = total_epochs
        self.strategy = strategy
        self.epoch_history = []
        self.weight_history = []

    def get_contrastive_weight(self, epoch):
        """
        Get contrastive learning weight based on training progress.

        Args:
            epoch (int): Current epoch number

        Returns:
            float: Contrastive learning weight
        """
        progress = epoch / self.total_epochs

        if self.strategy == 'progressive':
            # Progressive strategy: High -> Medium -> Low
            if progress < 0.3:
                weight = 0.8  # Early 30%: Emphasize contrastive learning
            elif progress < 0.7:
                weight = 0.4  # Middle 40%: Balanced approach
            else:
                weight = 0.2  # Late 30%: Focus on classification

        elif self.strategy == 'cosine':
            # Cosine decay from 0.8 to 0.2
            weight = 0.2 + 0.6 * (1 + math.cos(math.pi * progress)) / 2

        elif self.strategy == 'exponential':
            # Exponential decay
            weight = 0.8 * (0.25 ** progress)

        elif self.strategy == 'plateau':
            # Plateau strategy with step changes
            if progress < 0.25:
                weight = 0.8
            elif progress < 0.5:
                weight = 0.6
            elif progress < 0.75:
                weight = 0.4
            else:
                weight = 0.2

        else:  # 'fixed'
            weight = 0.4

        # Record history for analysis
        self.epoch_history.append(epoch)
        self.weight_history.append(weight)

        return weight

    def get_training_progress(self, epoch):
        """Get normalized training progress [0.0, 1.0]."""
        return min(epoch / self.total_epochs, 1.0)

    def visualize_schedule(self, save_path=None):
        """
        Visualize the loss weight schedule.

        Args:
            save_path (str, optional): Path to save the visualization
        """
        if not self.epoch_history:
            print("No scheduling history available for visualization.")
            return

        plt.figure(figsize=(10, 6))
        plt.plot(self.epoch_history, self.weight_history, 'b-', linewidth=2, marker='o', markersize=3)
        plt.xlabel('Epoch')
        plt.ylabel('Contrastive Loss Weight')
        plt.title(f'Adaptive Loss Weight Schedule ({self.strategy.capitalize()} Strategy)')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)

        # Add strategy explanation
        if self.strategy == 'progressive':
            plt.axvline(x=self.total_epochs * 0.3, color='r', linestyle='--', alpha=0.7)
            plt.axvline(x=self.total_epochs * 0.7, color='r', linestyle='--', alpha=0.7)
            plt.text(self.total_epochs * 0.15, 0.9, 'High Contrastive\n(Learn Relationships)',
                     ha='center', fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue"))
            plt.text(self.total_epochs * 0.5, 0.5, 'Balanced',
                     ha='center', fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen"))
            plt.text(self.total_epochs * 0.85, 0.3, 'Low Contrastive\n(Focus Classification)',
                     ha='center', fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()


class EnhancedContrastiveWormClassifier(nn.Module):
    """
    Enhanced C. elegans lifespan classifier with channel-level contrastive-guided attention.

    Key improvements:
    1. Channel-level attention modulation (vs. scalar modulation)
    2. Training progress awareness
    3. Enhanced attention statistics and visualization
    """

    def __init__(self, num_classes=2, pretrained=True, projection_dim=128,
                 temperature=0.5, intermediate_dim=16):
        super(EnhancedContrastiveWormClassifier, self).__init__()

        # Backbone network
        self.backbone = models.efficientnet_b3(pretrained=pretrained)
        feature_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        # === CORE ENHANCEMENT: Channel-Level Attention Modulator ===
        self.attention_modulator = EnhancedContrastiveAttentionModulator(
            channels=feature_dim,
            projection_dim=projection_dim,
            intermediate_dim=intermediate_dim
        )

        # Feature processing components
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Feature pyramid
        self.feature_pyramid = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(feature_dim, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten()
        )

        # Multi-scale feature fusion
        multiscale_dim = 256 * 16  # 256 channels × 4×4 spatial size

        # Feature integration
        self.feature_integration = nn.Sequential(
            nn.Linear(feature_dim + multiscale_dim, 1024),
            nn.GroupNorm(32, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.GroupNorm(16, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # Classifier
        self.classifier = nn.Linear(512, num_classes)

        # Contrastive learning module
        self.contrastive_module = WormContrastiveLearning(
            feature_dim=512,
            projection_dim=projection_dim,
            temperature=temperature
        )

        # Training progress tracking
        self.current_epoch = 0
        self.total_epochs = 200

    def set_training_progress(self, epoch, total_epochs):
        """Set training progress for adaptive attention modulation."""
        self.current_epoch = epoch
        self.total_epochs = total_epochs

    def forward(self, x, return_features=False, return_projections=False, return_attention=False):
        """
        Enhanced forward pass with channel-level contrastive-guided attention.

        Key innovation workflow:
        1. Extract backbone features
        2. Get contrastive projections for attention guidance
        3. Apply channel-level contrastive-guided attention modulation
        4. Process enhanced features for final classification
        """
        # Extract backbone features
        features = self.backbone.features(x)

        # Get training progress for adaptive modulation
        training_progress = min(self.current_epoch / self.total_epochs, 1.0)

        # Initial feature processing for contrastive learning guidance
        temp_global = self.global_pool(features).flatten(1)
        temp_multiscale = self.feature_pyramid(features)
        temp_combined = torch.cat([temp_global, temp_multiscale], dim=1)
        temp_integrated = self.feature_integration(temp_combined)
        contrastive_projections = self.contrastive_module(temp_integrated)

        # === CORE INNOVATION: Channel-Level Contrastive-Guided Attention ===
        enhanced_features, attention_info = self.attention_modulator(
            features, contrastive_projections, training_progress
        )

        # Final feature processing based on enhanced features
        global_features = self.global_pool(enhanced_features).flatten(1)
        multiscale_features = self.feature_pyramid(enhanced_features)
        combined_features = torch.cat([global_features, multiscale_features], dim=1)
        integrated_features = self.feature_integration(combined_features)

        # Classification and final contrastive learning
        logits = self.classifier(integrated_features)
        final_projections = self.contrastive_module(integrated_features)

        # Return results based on requirements
        outputs = [logits]
        if return_features:
            outputs.append(integrated_features)
        if return_projections:
            outputs.append(final_projections)
        if return_attention:
            outputs.append(attention_info)

        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def analyze_channel_modulation(self, dataloader, device, max_batches=10):
        """
        Comprehensive analysis of channel-level modulation effects.

        Args:
            dataloader: Data loader for analysis
            device: Computing device
            max_batches: Maximum number of batches to analyze

        Returns:
            dict: Detailed channel modulation statistics
        """
        self.eval()
        attention_info_list = []

        print("Analyzing channel-level modulation patterns...")
        with torch.no_grad():
            for i, (images, _) in enumerate(dataloader):
                if i >= max_batches:
                    break

                images = images.to(device)
                _, attention_info = self(images, return_attention=True)
                attention_info_list.append(attention_info)

        # Get comprehensive statistics
        stats = self.attention_modulator.get_channel_statistics(attention_info_list)

        if stats:
            print("\n=== Channel-Level Modulation Analysis ===")
            print(
                f"Global modulation strength: {stats['global_strength_mean']:.4f} ± {stats['global_strength_std']:.4f}")
            print(f"Channel diversity (std of means): {stats['channel_diversity']:.4f}")
            print(f"Effective modulation range: {stats['effective_modulation_range']:.4f}")
            print(f"Most modulated channels: {stats['most_modulated_channels']}")
            print(f"Least modulated channels: {stats['least_modulated_channels']}")

            # Comprehensive visualization
            self._visualize_channel_analysis(stats)

        return stats

    def _visualize_channel_analysis(self, stats):
        """Create comprehensive channel modulation visualizations."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. Channel modulation means
        axes[0, 0].plot(stats['channel_modulation_mean'])
        axes[0, 0].set_title('Channel-wise Average Modulation Weights')
        axes[0, 0].set_xlabel('Channel Index')
        axes[0, 0].set_ylabel('Modulation Weight')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Channel modulation standard deviations
        axes[0, 1].plot(stats['channel_modulation_std'], color='orange')
        axes[0, 1].set_title('Channel-wise Modulation Weight Std Dev')
        axes[0, 1].set_xlabel('Channel Index')
        axes[0, 1].set_ylabel('Standard Deviation')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Top modulated channels
        top_channels = stats['most_modulated_channels']
        top_values = stats['channel_modulation_mean'][top_channels]
        axes[0, 2].bar(range(len(top_channels)), top_values, color='green')
        axes[0, 2].set_title('Top 10 Most Modulated Channels')
        axes[0, 2].set_xlabel('Channel Rank')
        axes[0, 2].set_ylabel('Modulation Weight')

        # 4. Modulation weight distribution
        axes[1, 0].hist(stats['channel_modulation_mean'], bins=30, alpha=0.7, color='blue')
        axes[1, 0].set_title('Distribution of Channel Modulation Weights')
        axes[1, 0].set_xlabel('Modulation Weight')
        axes[1, 0].set_ylabel('Number of Channels')

        # 5. Modulation vs Channel Index (scatter)
        axes[1, 1].scatter(range(len(stats['channel_modulation_mean'])),
                           stats['channel_modulation_mean'], alpha=0.6, s=20)
        axes[1, 1].set_title('Modulation Weight vs Channel Index')
        axes[1, 1].set_xlabel('Channel Index')
        axes[1, 1].set_ylabel('Modulation Weight')

        # 6. Cumulative modulation effect
        sorted_weights = np.sort(stats['channel_modulation_mean'])[::-1]
        cumulative_effect = np.cumsum(sorted_weights) / np.sum(sorted_weights)
        axes[1, 2].plot(cumulative_effect)
        axes[1, 2].set_title('Cumulative Modulation Effect')
        axes[1, 2].set_xlabel('Channel Rank (sorted by weight)')
        axes[1, 2].set_ylabel('Cumulative Effect Ratio')
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('comprehensive_channel_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def visualize_attention(self, x, save_path=None):
        """Enhanced attention visualization with channel-level details."""
        self.eval()
        with torch.no_grad():
            _, attention_info = self(x, return_attention=True)

            if attention_info['contrastive_guided']:
                fig, axes = plt.subplots(2, 4, figsize=(20, 10))

                # Original image
                img = x[0].cpu().permute(1, 2, 0).numpy()
                img = (img - img.min()) / (img.max() - img.min())
                axes[0, 0].imshow(img)
                axes[0, 0].set_title('Original Image')
                axes[0, 0].axis('off')

                # Channel attention weights (top 50)
                channel_weights = attention_info['channel_weights'][0].cpu().numpy().flatten()
                axes[0, 1].bar(range(min(50, len(channel_weights))), channel_weights[:50])
                axes[0, 1].set_title('Channel Attention Weights (Top 50)')

                # Spatial attention weights
                spatial_weights = attention_info['spatial_weights'][0, 0].cpu().numpy()
                im1 = axes[0, 2].imshow(spatial_weights, cmap='hot')
                axes[0, 2].set_title('Spatial Attention Weights')
                plt.colorbar(im1, ax=axes[0, 2])

                # Channel modulation weights (top 50)
                channel_mod = attention_info['channel_modulation_weights'][0, :, 0, 0].cpu().numpy()
                axes[0, 3].bar(range(min(50, len(channel_mod))), channel_mod[:50])
                axes[0, 3].set_title('Channel Modulation Weights (Top 50)')

                # Global modulation strength
                global_strength = attention_info['global_modulation_strength'].cpu().numpy()
                axes[1, 0].bar(['Global Strength'], [global_strength])
                axes[1, 0].set_title(f'Global Modulation: {global_strength:.3f}')

                # Channel sensitivity (top 50)
                channel_sens = attention_info['channel_sensitivity'][0, :, 0, 0].cpu().numpy()
                axes[1, 1].bar(range(min(50, len(channel_sens))), channel_sens[:50])
                axes[1, 1].set_title('Channel Sensitivity (Top 50)')

                # Combined modulation effect
                combined_effect = channel_mod * channel_sens * global_strength
                axes[1, 2].bar(range(min(50, len(combined_effect))), combined_effect[:50])
                axes[1, 2].set_title('Combined Modulation Effect (Top 50)')

                # Final attention effect on spatial map
                final_spatial = spatial_weights * (1 + global_strength * np.mean(combined_effect))
                im2 = axes[1, 3].imshow(final_spatial, cmap='hot')
                axes[1, 3].set_title('Final Modulated Spatial Attention')
                plt.colorbar(im2, ax=axes[1, 3])

                plt.tight_layout()

                if save_path:
                    plt.savefig(save_path, dpi=300, bbox_inches='tight')
                else:
                    plt.show()

                return fig
            else:
                print("No contrastive guidance available for visualization.")
                return None


class EnhancedWormCombinedLoss(nn.Module):
    """
    Enhanced combined loss function with adaptive weight scheduling.

    Integrates classification loss and contrastive loss with dynamic weighting
    based on training progress for optimal learning curriculum.
    """

    def __init__(self, class_weights=None, loss_scheduler=None):
        super(EnhancedWormCombinedLoss, self).__init__()
        self.classification_loss = nn.CrossEntropyLoss(weight=class_weights)
        self.loss_scheduler = loss_scheduler
        self.current_epoch = 0

    def set_epoch(self, epoch):
        """Set current epoch for adaptive weight calculation."""
        self.current_epoch = epoch

    def forward(self, logits, labels, contrastive_module, projections):
        """
        Compute combined loss with adaptive weighting.

        Args:
            logits: Classification logits
            labels: Ground truth labels
            contrastive_module: Contrastive learning module
            projections: Contrastive projections

        Returns:
            tuple: (total_loss, classification_loss, contrastive_loss, contrastive_weight)
        """
        # Classification loss - focuses on prediction accuracy
        cls_loss = self.classification_loss(logits, labels)

        # Contrastive loss - focuses on feature space structure
        cont_loss = contrastive_module.contrastive_loss(projections, labels)

        # Get adaptive contrastive weight
        if self.loss_scheduler:
            contrastive_weight = self.loss_scheduler.get_contrastive_weight(self.current_epoch)
        else:
            contrastive_weight = 0.4  # Default weight

        # Weighted combined loss
        total_loss = cls_loss + contrastive_weight * cont_loss

        return total_loss, cls_loss, cont_loss, contrastive_weight


def create_optimizer(model, lr=1e-4, weight_decay=1e-4):
    """Create AdamW optimizer."""
    return optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay
    )


def create_scheduler(optimizer, T_0=10, T_mult=2, eta_min=1e-6):
    """Create cosine annealing warm restarts scheduler."""
    return optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=T_0,
        T_mult=T_mult,
        eta_min=eta_min
    )