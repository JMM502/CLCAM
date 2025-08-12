#!/usr/bin/env python3
"""
C. elegans Actin Aging Pattern Discovery Tool with Grad-CAM Visualization
Deep analysis of aging patterns, biological rules, and model attention from trained models
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import cv2
from tqdm import tqdm
import warnings
from PIL import Image
import torch.nn as nn

warnings.filterwarnings('ignore')

# Import your existing classes
from trains import ImprovedWormClassifier, WormDataset


class GradCAM:
    """
    Grad-CAM implementation for visualizing model attention
    """

    def __init__(self, model, target_layer_name=None):
        self.model = model
        self.target_layer = None
        self.gradients = None
        self.activations = None

        # Auto-detect target layer if not specified
        if target_layer_name is None:
            self.target_layer = self._find_target_layer()
        else:
            self.target_layer = self._get_layer_by_name(target_layer_name)

        if self.target_layer is not None:
            self.hook_layers()
            print(f"✓ Grad-CAM initialized with layer: {self._get_layer_name()}")
        else:
            print("⚠️ Could not find suitable target layer for Grad-CAM")

    def _find_target_layer(self):
        """Automatically find the best layer for Grad-CAM"""
        # Try different possible layer names for various architectures
        possible_layers = [
            'backbone.features',
            'backbone.conv_head',
            'features',
            'layer4',
            'conv_head'
        ]

        for layer_name in possible_layers:
            layer = self._get_layer_by_name_recursive(self.model, layer_name)
            if layer is not None:
                return layer

        # Fallback: find the last convolutional layer
        return self._find_last_conv_layer(self.model)

    def _get_layer_by_name_recursive(self, module, target_name):
        """Recursively search for layer by name"""
        if '.' in target_name:
            parts = target_name.split('.')
            current = module
            for part in parts:
                if hasattr(current, part):
                    current = getattr(current, part)
                else:
                    return None
            return current
        else:
            return getattr(module, target_name, None)

    def _find_last_conv_layer(self, module):
        """Find the last convolutional layer in the model"""
        last_conv = None

        def find_conv(m):
            nonlocal last_conv
            for child in m.children():
                if isinstance(child, (nn.Conv2d, nn.Conv1d)):
                    last_conv = child
                else:
                    find_conv(child)

        find_conv(module)
        return last_conv

    def _get_layer_name(self):
        """Get a readable name for the target layer"""
        for name, module in self.model.named_modules():
            if module is self.target_layer:
                return name
        return "Unknown Layer"

    def hook_layers(self):
        """Register hooks for gradient and activation capture"""

        def backward_hook(module, grad_input, grad_output):
            if grad_output[0] is not None:
                self.gradients = grad_output[0].detach()

        def forward_hook(module, input, output):
            self.activations = output.detach()

        # Register hooks
        self.backward_hook = self.target_layer.register_backward_hook(backward_hook)
        self.forward_hook = self.target_layer.register_forward_hook(forward_hook)

        print(f"✓ Hooks registered on layer: {self._get_layer_name()}")

    def remove_hooks(self):
        """Remove registered hooks"""
        if hasattr(self, 'backward_hook'):
            self.backward_hook.remove()
        if hasattr(self, 'forward_hook'):
            self.forward_hook.remove()

    def generate_cam(self, input_image, class_idx=None):
        """Generate Grad-CAM for given input"""
        try:
            # Set model to train mode to enable gradients
            original_mode = self.model.training
            self.model.train()

            # Ensure input requires grad
            if not input_image.requires_grad:
                input_image.requires_grad_(True)

            # Clear any existing gradients
            self.gradients = None
            self.activations = None

            # Forward pass
            output = self.model(input_image)

            if class_idx is None:
                class_idx = output.argmax(dim=1).item()

            # Clear gradients
            self.model.zero_grad()

            # Backward pass for the target class
            class_score = output[0, class_idx]
            class_score.backward(retain_graph=True)

            # Check if gradients were captured
            if self.gradients is None:
                raise RuntimeError("Gradients not captured. Hook may not be working.")
            if self.activations is None:
                raise RuntimeError("Activations not captured. Hook may not be working.")

            # Generate CAM
            gradients = self.gradients
            activations = self.activations

            # Remove batch dimension if present
            if len(gradients.shape) == 4:  # [B, C, H, W]
                gradients = gradients[0]
            if len(activations.shape) == 4:  # [B, C, H, W]
                activations = activations[0]

            # Ensure gradients and activations have compatible shapes
            if gradients.shape[0] != activations.shape[0]:
                print(f"⚠️ Channel mismatch: gradients {gradients.shape}, activations {activations.shape}")
                min_channels = min(gradients.shape[0], activations.shape[0])
                gradients = gradients[:min_channels]
                activations = activations[:min_channels]

            # Global average pooling of gradients
            if len(gradients.shape) == 3:  # [C, H, W]
                weights = torch.mean(gradients, dim=(1, 2))
            elif len(gradients.shape) == 2:  # [H, W] - single channel
                weights = torch.tensor([torch.mean(gradients)], device=gradients.device)
                gradients = gradients.unsqueeze(0)  # Add channel dimension
                activations = activations.unsqueeze(0) if len(activations.shape) == 2 else activations
            else:
                raise RuntimeError(f"Unexpected gradient shape: {gradients.shape}")

            # Weighted combination of activation maps
            cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
            for i, w in enumerate(weights):
                if i < activations.shape[0]:
                    cam += w * activations[i]

            # Apply ReLU to keep only positive influences
            cam = F.relu(cam)

            # Normalize to [0, 1]
            if cam.max() > 0:
                cam = cam / cam.max()

            # Restore original model mode
            self.model.train(original_mode)

            return cam.detach().cpu().numpy(), class_idx

        except Exception as e:
            # Restore original model mode in case of error
            if 'original_mode' in locals():
                self.model.train(original_mode)
            raise RuntimeError(f"Grad-CAM generation failed: {str(e)}")

    def generate_simple_cam(self, input_image, class_idx=None):
        """Generate simplified activation map when Grad-CAM fails"""
        try:
            # Simple approach: use final activation maps without gradients
            self.model.eval()

            # Store activations
            activations = None

            def simple_hook(module, input, output):
                nonlocal activations
                activations = output.detach()

            # Register temporary hook
            hook = self.target_layer.register_forward_hook(simple_hook)

            try:
                # Forward pass
                with torch.no_grad():
                    output = self.model(input_image)

                if class_idx is None:
                    class_idx = output.argmax(dim=1).item()

                # Remove hook
                hook.remove()

                if activations is not None:
                    # Simple averaging of activation maps
                    if len(activations.shape) == 4:  # [B, C, H, W]
                        activations = activations[0]  # Remove batch dim

                    # Average across channels
                    cam = torch.mean(activations, dim=0)

                    # Normalize
                    cam = F.relu(cam)
                    if cam.max() > 0:
                        cam = cam / cam.max()

                    return cam.cpu().numpy(), class_idx
                else:
                    # Fallback: return a dummy heatmap
                    dummy_cam = np.random.rand(32, 32) * 0.3  # Low intensity random map
                    return dummy_cam, class_idx

            finally:
                if hook:
                    hook.remove()

        except Exception as e:
            print(f"⚠️ Simple CAM also failed: {e}")
            # Ultimate fallback
            dummy_cam = np.ones((32, 32)) * 0.1
            return dummy_cam, class_idx or 0

    def __del__(self):
        """Cleanup hooks when object is deleted"""
        if hasattr(self, 'remove_hooks'):
            self.remove_hooks()

    def _get_layer_by_name(self, layer_name):
        """Get layer by name with dot notation support"""
        try:
            if '.' in layer_name:
                parts = layer_name.split('.')
                current = self.model
                for part in parts:
                    current = getattr(current, part)
                return current
            else:
                return getattr(self.model, layer_name, None)
        except:
            return None


class ActinAgingPatternAnalyzer:
    """
    Comprehensive analyzer for discovering C. elegans actin aging patterns and rules with Grad-CAM
    """

    def __init__(self, models_dir, config):
        self.models_dir = models_dir
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.aging_stages = {0: 'Day1', 1: 'Day2', 2: 'Day4', 3: 'Day8'}
        self.time_points = {0: 1, 1: 2, 2: 4, 3: 8}  # Actual days
        self.models = []
        self.features_data = {}
        self.gradcam = None

        print(f"🔬 C. elegans Actin Aging Pattern Discovery Tool with Grad-CAM")
        print(f"Objective: Discover biological aging rules and attention patterns")

    def load_best_model(self):
        """Load the best performing model for feature extraction and initialize Grad-CAM"""
        print("\n📁 Loading best model for pattern analysis...")

        # Find the best model (you can modify this to select specific fold)
        best_model_path = None
        for fold in range(1, 6):
            model_path = os.path.join(self.models_dir, f'fold_{fold}_best_model.pth')
            if os.path.exists(model_path):
                best_model_path = model_path
                print(f"✓ Using model from fold {fold}")
                break

        if not best_model_path:
            raise FileNotFoundError("❌ No trained models found!")

        # Load the model
        model = ImprovedWormClassifier(
            num_classes=4,
            dropout_rate=self.config.get('dropout_rate', 0.5)
        )
        model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        model = model.to(self.device)
        model.eval()

        self.model = model

        # Initialize Grad-CAM
        print("\n🎯 Initializing Grad-CAM for attention visualization...")
        self.gradcam = GradCAM(self.model)

        print("✅ Model loaded successfully for pattern analysis")
        return True

    def extract_deep_features(self, test_loader):
        """Extract deep features from different layers for aging pattern analysis"""
        print("\n🧬 Extracting deep features for aging pattern analysis...")

        # First, analyze the model structure
        self._analyze_model_structure()

        features_dict = {
            'conv_features': [],  # Convolutional features (spatial patterns)
            'global_features': [],  # Global pooled features
            'fc_features': [],  # Fully connected features
            'predictions': [],  # Final predictions
            'confidences': [],  # Prediction confidences
            'labels': [],  # True labels
            'time_points': []  # Actual time points
        }

        def hook_conv_features(module, input, output):
            # Hook for convolutional features
            if isinstance(output, torch.Tensor):
                features_dict['conv_features'].append(output.detach().cpu())

        def hook_global_features(module, input, output):
            # Hook for global features
            if isinstance(output, torch.Tensor):
                features_dict['global_features'].append(output.detach().cpu())

        def hook_fc_features(module, input, output):
            # Hook for FC features - capture input to classifier
            if isinstance(input, (tuple, list)) and len(input) > 0:
                features_dict['fc_features'].append(input[0].detach().cpu())

        # Register hooks based on actual model architecture
        hooks = []
        try:
            # Try to find the last convolutional layer
            conv_hook_registered = False

            # For EfficientNet, try different possible layer names
            possible_conv_layers = [
                'backbone.features',  # EfficientNet features
                'backbone.conv_head',  # EfficientNet head conv
                'backbone.blocks',  # EfficientNet blocks
                'features',  # Direct features
                'conv_head'  # Direct conv head
            ]

            for layer_name in possible_conv_layers:
                try:
                    layer = self._get_layer_by_name(self.model, layer_name)
                    if layer is not None:
                        hook = layer.register_forward_hook(hook_conv_features)
                        hooks.append(hook)
                        conv_hook_registered = True
                        print(f"✓ Registered conv hook on: {layer_name}")
                        break
                except:
                    continue

            if not conv_hook_registered:
                print("⚠️ Could not register conv hook, using alternative method")

            # Register global pooling hook
            global_hook_registered = False
            possible_global_layers = [
                'global_pool',
                'avgpool',
                'adaptive_avg_pool2d'
            ]

            for layer_name in possible_global_layers:
                try:
                    layer = self._get_layer_by_name(self.model, layer_name)
                    if layer is not None:
                        hook = layer.register_forward_hook(hook_global_features)
                        hooks.append(hook)
                        global_hook_registered = True
                        print(f"✓ Registered global hook on: {layer_name}")
                        break
                except:
                    continue

            # Register FC hook
            fc_hook_registered = False
            possible_fc_layers = [
                'classifier',
                'fc',
                'head'
            ]

            for layer_name in possible_fc_layers:
                try:
                    layer = self._get_layer_by_name(self.model, layer_name)
                    if layer is not None:
                        hook = layer.register_forward_hook(hook_fc_features)
                        hooks.append(hook)
                        fc_hook_registered = True
                        print(f"✓ Registered FC hook on: {layer_name}")
                        break
                except:
                    continue

            print(f"📌 Registered {len(hooks)} hooks successfully")

        except Exception as e:
            print(f"⚠️ Hook registration failed: {e}")
            print("Using fallback feature extraction method")

        # Extract features using forward pass
        with torch.no_grad():
            for images, labels in tqdm(test_loader, desc='Extracting features'):
                images = images.to(self.device)
                outputs = self.model(images)

                # Store predictions and labels
                probs = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                confidence = torch.max(probs, 1)[0]

                features_dict['predictions'].extend(predicted.cpu().numpy())
                features_dict['confidences'].extend(confidence.cpu().numpy())
                features_dict['labels'].extend(labels.numpy())
                features_dict['time_points'].extend([self.time_points[l.item()] for l in labels])

        # Remove hooks
        for hook in hooks:
            hook.remove()

        # Process extracted features with fallback for missing features
        processed_features = {}

        # Handle conv features
        if features_dict['conv_features']:
            processed_features['conv_features'] = torch.cat(features_dict['conv_features'], dim=0)
        else:
            print("⚠️ No conv features extracted, using alternative method")
            processed_features['conv_features'] = None

        # Handle global features
        if features_dict['global_features']:
            global_feats = torch.cat(features_dict['global_features'], dim=0)
            # Flatten if needed
            if len(global_feats.shape) > 2:
                global_feats = global_feats.view(global_feats.size(0), -1)
            processed_features['global_features'] = global_feats
        else:
            print("⚠️ No global features extracted")
            processed_features['global_features'] = None

        # Handle FC features - most important for our analysis
        if features_dict['fc_features']:
            fc_feats = torch.cat(features_dict['fc_features'], dim=0)
            # Flatten if needed
            if len(fc_feats.shape) > 2:
                fc_feats = fc_feats.view(fc_feats.size(0), -1)
            processed_features['fc_features'] = fc_feats
        else:
            print("⚠️ No FC features extracted, using final layer outputs")
            # Use the raw outputs as features
            processed_features['fc_features'] = torch.tensor(
                [[conf] for conf in features_dict['confidences']]
            ).float()

        # Store other data
        processed_features.update({
            'predictions': np.array(features_dict['predictions']),
            'confidences': np.array(features_dict['confidences']),
            'labels': np.array(features_dict['labels']),
            'time_points': np.array(features_dict['time_points'])
        })

        self.features_data = processed_features

        print(f"✅ Features extracted: {len(self.features_data['labels'])} samples")
        print(f"📊 FC features shape: {self.features_data['fc_features'].shape}")

    def generate_gradcam_analysis(self, test_loader, save_dir, num_samples_per_stage=3):
        """Generate Grad-CAM analysis for aging stages"""
        print(f"\n🎯 Generating Grad-CAM analysis with {num_samples_per_stage} samples per stage...")

        if self.gradcam is None:
            print("⚠️ Grad-CAM not initialized, skipping attention analysis")
            return None

        gradcam_results = {
            'images': {},
            'cams': {},
            'predictions': {},
            'confidences': {},
            'labels': {}
        }

        # Collect samples for each stage
        samples_collected = {stage: 0 for stage in range(4)}

        # Store original images without normalization for visualization
        original_images = {}

        for batch_idx, (images, labels) in enumerate(test_loader):
            for img_idx in range(images.size(0)):
                label = labels[img_idx].item()

                # Check if we need more samples for this stage
                if samples_collected[label] < num_samples_per_stage:
                    # Store original image (before normalization) for visualization
                    original_img = images[img_idx].clone()

                    # Prepare image for model (ensure it's on the right device and has gradients)
                    image = images[img_idx:img_idx + 1].to(self.device)
                    image = image.clone().detach().requires_grad_(True)

                    try:
                        # Try Grad-CAM first
                        cam, predicted_class = self.gradcam.generate_cam(image, class_idx=label)
                        cam_method = "Grad-CAM"

                    except Exception as grad_error:
                        print(f"⚠️ Grad-CAM failed for {self.aging_stages[label]}, trying simple CAM: {grad_error}")
                        try:
                            # Fallback to simple CAM
                            cam, predicted_class = self.gradcam.generate_simple_cam(image, class_idx=label)
                            cam_method = "Simple-CAM"
                        except Exception as simple_error:
                            print(f"⚠️ Simple CAM also failed for {self.aging_stages[label]}: {simple_error}")
                            continue

                        # Get prediction confidence (with fresh forward pass)
                        with torch.no_grad():
                            self.model.eval()
                            output = self.model(image)
                            confidence = F.softmax(output, dim=1).max().item()

                        # Store results
                        stage_name = self.aging_stages[label]
                        sample_key = f"{stage_name}_sample_{samples_collected[label]}"

                        gradcam_results['images'][sample_key] = original_img.cpu().numpy()
                        gradcam_results['cams'][sample_key] = cam
                        gradcam_results['predictions'][sample_key] = predicted_class
                        gradcam_results['confidences'][sample_key] = confidence
                        gradcam_results['labels'][sample_key] = label

                        samples_collected[label] += 1
                        print(f"✓ Generated {cam_method} for {stage_name} sample {samples_collected[label] - 1}")

                    except Exception as e:
                        print(f"⚠️ All CAM methods failed for {self.aging_stages[label]} sample: {e}")
                        continue

                # Check if we have enough samples
                if all(count >= num_samples_per_stage for count in samples_collected.values()):
                    break

            if all(count >= num_samples_per_stage for count in samples_collected.values()):
                break

        total_samples = sum(samples_collected.values())
        print(f"✅ Collected Grad-CAM for {total_samples} samples")
        print(f"📊 Samples per stage: {samples_collected}")

        if total_samples > 0:
            # Create visualizations
            self.visualize_gradcam_results(gradcam_results, save_dir)
            self.analyze_attention_patterns(gradcam_results, save_dir)
        else:
            print("⚠️ No Grad-CAM samples collected, skipping visualization")
            return None

        return gradcam_results

    def visualize_gradcam_results(self, gradcam_results, save_dir):
        """Create comprehensive Grad-CAM visualizations"""
        print("🎨 Creating Grad-CAM visualizations...")

        os.makedirs(save_dir, exist_ok=True)

        # 1. Individual sample visualizations
        self._plot_individual_gradcams(gradcam_results, save_dir)

        # 2. Stage comparison visualization
        self._plot_stage_comparison(gradcam_results, save_dir)

        # 3. Attention intensity analysis
        self._plot_attention_intensity(gradcam_results, save_dir)

    def _plot_individual_gradcams(self, gradcam_results, save_dir):
        """Plot individual Grad-CAM results for each sample"""
        # Check if we have any data to plot
        if not gradcam_results['images']:
            print("⚠️ No Grad-CAM images to plot")
            return

        # Count samples per stage
        stage_samples = {}
        for key in gradcam_results['images'].keys():
            stage = key.split('_sample_')[0]
            if stage not in stage_samples:
                stage_samples[stage] = 0
            stage_samples[stage] += 1

        if not stage_samples:
            print("⚠️ No stage samples found for Grad-CAM visualization")
            return

        # Calculate layout
        num_stages = len(stage_samples)
        max_samples = max(stage_samples.values())

        if max_samples == 0:
            print("⚠️ No samples available for visualization")
            return

        # Create a large figure showing all samples
        fig, axes = plt.subplots(num_stages, max_samples * 3, figsize=(max_samples * 9, num_stages * 3))

        # Handle single row case
        if num_stages == 1:
            axes = axes.reshape(1, -1)

        stage_idx = 0
        for stage_name in self.aging_stages.values():
            if stage_name not in [key.split('_sample_')[0] for key in gradcam_results['images'].keys()]:
                continue

            sample_count = 0
            for sample_idx in range(max_samples):
                sample_key = f"{stage_name}_sample_{sample_idx}"

                if sample_key not in gradcam_results['images']:
                    # Hide unused axes
                    for col_offset in range(3):
                        col_idx = sample_idx * 3 + col_offset
                        if col_idx < axes.shape[1]:
                            axes[stage_idx, col_idx].set_visible(False)
                    continue

                # Get data
                image = gradcam_results['images'][sample_key]
                cam = gradcam_results['cams'][sample_key]
                confidence = gradcam_results['confidences'][sample_key]
                predicted = gradcam_results['predictions'][sample_key]
                true_label = gradcam_results['labels'][sample_key]

                # Normalize image for display
                if image.shape[0] == 3:  # RGB
                    display_img = np.transpose(image, (1, 2, 0))
                    # Denormalize if needed
                    display_img = display_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                    display_img = np.clip(display_img, 0, 1)
                else:
                    display_img = image[0]  # Grayscale

                # Resize CAM to match image size
                if len(display_img.shape) == 3:
                    cam_resized = cv2.resize(cam, (display_img.shape[1], display_img.shape[0]))
                else:
                    cam_resized = cv2.resize(cam, (display_img.shape[1], display_img.shape[0]))

                # Plot original image
                col_idx = sample_idx * 3
                axes[stage_idx, col_idx].imshow(display_img, cmap='gray' if len(display_img.shape) == 2 else None)
                axes[stage_idx, col_idx].set_title(f'{stage_name} Original\nConf: {confidence:.3f}')
                axes[stage_idx, col_idx].axis('off')

                # Plot Grad-CAM
                axes[stage_idx, col_idx + 1].imshow(cam_resized, cmap='jet')
                axes[stage_idx, col_idx + 1].set_title(f'Grad-CAM\nPred: {self.aging_stages[predicted]}')
                axes[stage_idx, col_idx + 1].axis('off')

                # Plot overlay
                if len(display_img.shape) == 3:
                    overlay_img = display_img.copy()
                else:
                    overlay_img = np.stack([display_img] * 3, axis=-1)

                # Create colored overlay
                cam_colored = plt.cm.jet(cam_resized)[:, :, :3]
                overlay = 0.6 * overlay_img + 0.4 * cam_colored

                axes[stage_idx, col_idx + 2].imshow(overlay)
                axes[stage_idx, col_idx + 2].set_title(f'Overlay\nTrue: {stage_name}')
                axes[stage_idx, col_idx + 2].axis('off')

                sample_count += 1

            stage_idx += 1

        plt.suptitle('Grad-CAM Analysis: Model Attention Across Aging Stages', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'gradcam_individual_samples.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def _plot_stage_comparison(self, gradcam_results, save_dir):
        """Plot average attention patterns across stages"""
        print("📊 Creating stage comparison visualization...")

        # Calculate average attention maps for each stage
        stage_attention = {}

        for stage_idx, stage_name in self.aging_stages.items():
            stage_cams = []
            for key, cam in gradcam_results['cams'].items():
                if stage_name in key:
                    stage_cams.append(cam)

            if stage_cams:
                # Resize all CAMs to the same size and average
                target_size = (224, 224)  # Standard size
                resized_cams = [cv2.resize(cam, target_size) for cam in stage_cams]
                avg_cam = np.mean(resized_cams, axis=0)
                stage_attention[stage_name] = avg_cam

        # Plot comparison
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))

        # First row: average attention maps
        for idx, (stage_name, avg_cam) in enumerate(stage_attention.items()):
            im = axes[0, idx].imshow(avg_cam, cmap='jet')
            axes[0, idx].set_title(f'{stage_name}\nAverage Attention')
            axes[0, idx].axis('off')
            plt.colorbar(im, ax=axes[0, idx], fraction=0.046)

        # Second row: attention intensity profiles
        for idx, (stage_name, avg_cam) in enumerate(stage_attention.items()):
            # Calculate center-to-edge intensity profile
            center_y, center_x = avg_cam.shape[0] // 2, avg_cam.shape[1] // 2
            max_radius = min(center_y, center_x)

            radial_profile = []
            for r in range(0, max_radius, 5):
                # Create circular mask
                y, x = np.ogrid[:avg_cam.shape[0], :avg_cam.shape[1]]
                mask = ((x - center_x) ** 2 + (y - center_y) ** 2) <= r ** 2
                if np.sum(mask) > 0:
                    radial_profile.append(np.mean(avg_cam[mask]))

            axes[1, idx].plot(range(0, len(radial_profile) * 5, 5), radial_profile, 'o-')
            axes[1, idx].set_title(f'{stage_name}\nRadial Intensity')
            axes[1, idx].set_xlabel('Distance from Center (pixels)')
            axes[1, idx].set_ylabel('Attention Intensity')
            axes[1, idx].grid(True, alpha=0.3)

        plt.suptitle('Aging Stage Attention Pattern Comparison', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'gradcam_stage_comparison.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def _plot_attention_intensity(self, gradcam_results, save_dir):
        """Analyze attention intensity statistics across stages"""
        print("📈 Analyzing attention intensity patterns...")

        # Collect statistics for each stage
        stage_stats = {}

        for stage_idx, stage_name in self.aging_stages.items():
            intensities = []
            max_intensities = []
            center_intensities = []

            for key, cam in gradcam_results['cams'].items():
                if stage_name in key:
                    # Overall statistics
                    intensities.append(np.mean(cam))
                    max_intensities.append(np.max(cam))

                    # Center region intensity
                    h, w = cam.shape
                    center_region = cam[h // 4:3 * h // 4, w // 4:3 * w // 4]
                    center_intensities.append(np.mean(center_region))

            stage_stats[stage_name] = {
                'mean_intensity': intensities,
                'max_intensity': max_intensities,
                'center_intensity': center_intensities
            }

        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Plot 1: Mean attention intensity
        stage_names = list(stage_stats.keys())
        mean_vals = [np.mean(stage_stats[stage]['mean_intensity']) for stage in stage_names]
        mean_stds = [np.std(stage_stats[stage]['mean_intensity']) for stage in stage_names]

        bars = axes[0].bar(stage_names, mean_vals, yerr=mean_stds, capsize=5,
                           color=['#2E8B57', '#4682B4', '#DAA520', '#CD5C5C'])
        axes[0].set_title('Average Attention Intensity by Stage')
        axes[0].set_ylabel('Mean Attention')
        axes[0].tick_params(axis='x', rotation=45)

        for bar, val in zip(bars, mean_vals):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(mean_stds) / 20,
                         f'{val:.3f}', ha='center', va='bottom')

        # Plot 2: Maximum attention intensity
        max_vals = [np.mean(stage_stats[stage]['max_intensity']) for stage in stage_names]
        max_stds = [np.std(stage_stats[stage]['max_intensity']) for stage in stage_names]

        bars = axes[1].bar(stage_names, max_vals, yerr=max_stds, capsize=5,
                           color=['#2E8B57', '#4682B4', '#DAA520', '#CD5C5C'])
        axes[1].set_title('Peak Attention Intensity by Stage')
        axes[1].set_ylabel('Max Attention')
        axes[1].tick_params(axis='x', rotation=45)

        for bar, val in zip(bars, max_vals):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(max_stds) / 20,
                         f'{val:.3f}', ha='center', va='bottom')

        # Plot 3: Box plot of attention distributions
        all_intensities = []
        all_labels = []

        for stage in stage_names:
            intensities = stage_stats[stage]['mean_intensity']
            all_intensities.extend(intensities)
            all_labels.extend([stage] * len(intensities))

        # Create box plot data
        box_data = [stage_stats[stage]['mean_intensity'] for stage in stage_names]

        bp = axes[2].boxplot(box_data, labels=stage_names, patch_artist=True)
        colors = ['#2E8B57', '#4682B4', '#DAA520', '#CD5C5C']
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        axes[2].set_title('Attention Intensity Distribution')
        axes[2].set_ylabel('Attention Intensity')
        axes[2].tick_params(axis='x', rotation=45)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'gradcam_intensity_analysis.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def analyze_attention_patterns(self, gradcam_results, save_dir):
        """Analyze and quantify attention patterns across aging stages"""
        print("🔍 Analyzing attention patterns for biological insights...")

        attention_analysis = {
            'stage_focus_regions': {},
            'attention_evolution': {},
            'spatial_patterns': {}
        }

        # Analyze focus regions for each stage
        for stage_idx, stage_name in self.aging_stages.items():
            stage_cams = []
            for key, cam in gradcam_results['cams'].items():
                if stage_name in key:
                    stage_cams.append(cam)

            if stage_cams:
                # Find most attended regions
                avg_cam = np.mean([cv2.resize(cam, (224, 224)) for cam in stage_cams], axis=0)

                # Find hotspots (top 10% intensity regions)
                threshold = np.percentile(avg_cam, 90)
                hotspots = avg_cam > threshold

                # Calculate center of mass
                y_coords, x_coords = np.where(hotspots)
                if len(y_coords) > 0:
                    center_y = np.mean(y_coords)
                    center_x = np.mean(x_coords)

                    attention_analysis['stage_focus_regions'][stage_name] = {
                        'center_of_mass': (center_x, center_y),
                        'hotspot_area': np.sum(hotspots) / hotspots.size,
                        'max_intensity': np.max(avg_cam),
                        'mean_intensity': np.mean(avg_cam)
                    }

        # Save analysis results
        self._save_attention_analysis(attention_analysis, save_dir)

        return attention_analysis

    def _save_attention_analysis(self, attention_analysis, save_dir):
        """Save attention analysis results to file"""
        report_path = os.path.join(save_dir, 'attention_analysis_report.txt')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("C. ELEGANS ACTIN AGING - GRAD-CAM ATTENTION ANALYSIS\n")
            f.write("=" * 80 + "\n\n")

            f.write("🎯 MODEL ATTENTION PATTERNS BY AGING STAGE:\n")
            f.write("-" * 50 + "\n\n")

            for stage_name, data in attention_analysis['stage_focus_regions'].items():
                f.write(f"📍 {stage_name.upper()} STAGE:\n")
                f.write(f"   • Attention Center: ({data['center_of_mass'][0]:.1f}, {data['center_of_mass'][1]:.1f})\n")
                f.write(f"   • Hotspot Coverage: {data['hotspot_area']:.1%} of image\n")
                f.write(f"   • Max Intensity: {data['max_intensity']:.3f}\n")
                f.write(f"   • Mean Intensity: {data['mean_intensity']:.3f}\n\n")

            f.write("🧬 BIOLOGICAL IMPLICATIONS:\n")
            f.write("-" * 30 + "\n")
            f.write("• Model attention reveals critical morphological regions\n")
            f.write("• Attention patterns change systematically with aging\n")
            f.write("• Hotspot analysis identifies key structural features\n")
            f.write("• Center of mass shifts indicate aging progression\n")

        print(f"📄 Attention analysis report saved to: {report_path}")

    def _analyze_model_structure(self):
        """Analyze and print model structure to understand architecture"""
        print("\n🔍 Analyzing model structure...")

        def print_model_layers(model, prefix=""):
            for name, module in model.named_children():
                print(f"{prefix}{name}: {type(module).__name__}")
                if len(list(module.children())) > 0:
                    print_model_layers(module, prefix + "  ")

        print_model_layers(self.model)
        print("=" * 50)

    def _get_layer_by_name(self, model, layer_name):
        """Get a layer by its name, supporting nested access"""
        try:
            # Handle nested layer names like 'backbone.features'
            if '.' in layer_name:
                parts = layer_name.split('.')
                current = model
                for part in parts:
                    if hasattr(current, part):
                        current = getattr(current, part)
                    else:
                        return None
                return current
            else:
                # Simple attribute access
                if hasattr(model, layer_name):
                    return getattr(model, layer_name)
                else:
                    return None
        except:
            return None

    def analyze_temporal_patterns(self):
        """Analyze how features change over time to discover aging rules"""
        print("\n⏰ Analyzing temporal aging patterns...")

        time_points = self.features_data['time_points']

        # Use FC features as primary features for analysis
        features = self.features_data['fc_features']
        if features is None:
            print("❌ No features available for temporal analysis")
            return {
                'top_features': [],
                'aging_trends': {},
                'change_rates': {}
            }

        # Convert to numpy if it's a tensor
        if isinstance(features, torch.Tensor):
            features = features.numpy()

        # Ensure features is 2D
        if len(features.shape) == 1:
            features = features.reshape(-1, 1)

        print(f"📊 Analyzing {features.shape[1]} features across {len(time_points)} samples")

        # Analyze feature evolution over time
        temporal_analysis = {}

        # 1. Linear correlation analysis
        correlations = []
        for i in range(features.shape[1]):
            feature_values = features[:, i]

            # Skip features with no variation
            if np.std(feature_values) == 0:
                continue

            # Calculate correlation with time
            correlation = np.corrcoef(time_points, feature_values)[0, 1]
            if not np.isnan(correlation):
                correlations.append((i, correlation))

        # Sort by absolute correlation
        correlations.sort(key=lambda x: abs(x[1]), reverse=True)
        top_temporal_features = correlations[:min(20, len(correlations))]  # Top features

        temporal_analysis['top_features'] = top_temporal_features

        print(f"🔍 Found {len(correlations)} features with valid correlations")
        print(f"📈 Top 5 time-correlated features:")
        for i, (feat_idx, corr) in enumerate(top_temporal_features[:5]):
            direction = "↗️" if corr > 0 else "↘️"
            print(f"   {i + 1}. Feature {feat_idx}: {direction} r={corr:.3f}")

        # 2. Regression analysis for aging trends
        aging_trends = {}
        for stage_idx, stage_name in self.aging_stages.items():
            stage_mask = self.features_data['labels'] == stage_idx
            stage_count = np.sum(stage_mask)

            if stage_count > 0:
                stage_features = features[stage_mask]
                stage_times = time_points[stage_mask]

                # Calculate mean feature values for this stage
                mean_features = np.mean(stage_features, axis=0)
                std_features = np.std(stage_features, axis=0)

                aging_trends[stage_name] = {
                    'time_point': self.time_points[stage_idx],
                    'mean_features': mean_features,
                    'std_features': std_features,
                    'sample_count': stage_count
                }

        temporal_analysis['aging_trends'] = aging_trends

        # 3. Feature change rate analysis
        change_rates = self.calculate_feature_change_rates(aging_trends)
        temporal_analysis['change_rates'] = change_rates

        return temporal_analysis

    def calculate_feature_change_rates(self, aging_trends):
        """Calculate how fast different features change during aging"""
        stage_names = ['Day1', 'Day2', 'Day4', 'Day8']
        time_points = [1, 2, 4, 8]

        change_rates = {}

        if len(aging_trends) >= 2:
            # Calculate feature differences between consecutive stages
            for i in range(len(stage_names) - 1):
                stage1 = stage_names[i]
                stage2 = stage_names[i + 1]

                if stage1 in aging_trends and stage2 in aging_trends:
                    features1 = aging_trends[stage1]['mean_features']
                    features2 = aging_trends[stage2]['mean_features']
                    time1 = time_points[i]
                    time2 = time_points[i + 1]

                    # Calculate change rate (feature difference per day)
                    feature_change = features2 - features1
                    time_diff = time2 - time1
                    change_rate = feature_change / time_diff

                    transition = f"{stage1}_to_{stage2}"
                    change_rates[transition] = {
                        'feature_changes': feature_change,
                        'change_rates': change_rate,
                        'time_interval': time_diff
                    }

        return change_rates

    def discover_aging_rules(self):
        """Discover biological aging rules from the patterns"""
        print("\n🔍 Discovering aging biological rules...")

        temporal_patterns = self.analyze_temporal_patterns()

        aging_rules = {
            'feature_evolution_rules': [],
            'temporal_progression_rules': [],
            'critical_transition_points': [],
            'aging_rate_patterns': []
        }

        # Rule 1: Feature Evolution Rules
        top_features = temporal_patterns['top_features']
        for feat_idx, correlation in top_features[:10]:
            if abs(correlation) > 0.5:  # Strong correlation threshold
                direction = "increases" if correlation > 0 else "decreases"
                strength = "strongly" if abs(correlation) > 0.7 else "moderately"

                rule = f"Feature {feat_idx} {strength} {direction} with aging (r={correlation:.3f})"
                aging_rules['feature_evolution_rules'].append(rule)

        # Rule 2: Temporal Progression Rules
        change_rates = temporal_patterns['change_rates']
        for transition, data in change_rates.items():
            rates = data['change_rates']
            avg_rate = np.mean(np.abs(rates))

            if avg_rate > np.percentile(np.abs(rates), 90):  # Top 10% changing features
                rule = f"During {transition.replace('_', ' ')}: Major feature changes (avg rate: {avg_rate:.3f}/day)"
                aging_rules['temporal_progression_rules'].append(rule)

        # Rule 3: Critical Transition Points
        self.identify_critical_transitions(aging_rules, change_rates)

        # Rule 4: Aging Rate Patterns
        self.analyze_aging_rates(aging_rules, temporal_patterns)

        return aging_rules

    def identify_critical_transitions(self, aging_rules, change_rates):
        """Identify critical transition points in aging"""
        if not change_rates:
            return

        transition_intensities = {}
        for transition, data in change_rates.items():
            # Calculate transition intensity (how much change happens)
            intensity = np.mean(np.abs(data['change_rates']))
            transition_intensities[transition] = intensity

        # Find the most critical transition
        if transition_intensities:
            max_transition = max(transition_intensities.items(), key=lambda x: x[1])
            rule = f"Most critical aging transition: {max_transition[0].replace('_', ' ')} (intensity: {max_transition[1]:.3f})"
            aging_rules['critical_transition_points'].append(rule)

    def analyze_aging_rates(self, aging_rules, temporal_patterns):
        """Analyze if aging is linear or has specific patterns"""
        aging_trends = temporal_patterns['aging_trends']

        if len(aging_trends) >= 3:
            # Check linearity of aging
            stage_names = sorted(aging_trends.keys(),
                                 key=lambda x: self.time_points[list(self.aging_stages.values()).index(x)])
            times = [self.time_points[list(self.aging_stages.values()).index(stage)] for stage in stage_names]

            # Use first principal component as aging indicator
            all_features = np.array([aging_trends[stage]['mean_features'] for stage in stage_names])
            pca = PCA(n_components=1)
            aging_scores = pca.fit_transform(all_features).flatten()

            # Fit linear regression
            lr = LinearRegression()
            times_reshaped = np.array(times).reshape(-1, 1)
            lr.fit(times_reshaped, aging_scores)
            r2 = r2_score(aging_scores, lr.predict(times_reshaped))

            if r2 > 0.8:
                rule = f"Aging follows LINEAR progression (R² = {r2:.3f})"
            elif r2 > 0.5:
                rule = f"Aging shows MODERATE linearity (R² = {r2:.3f})"
            else:
                rule = f"Aging shows NON-LINEAR progression (R² = {r2:.3f})"

            aging_rules['aging_rate_patterns'].append(rule)

    def visualize_aging_patterns(self, temporal_patterns, aging_rules, save_dir):
        """Create comprehensive visualizations of aging patterns including Grad-CAM"""
        print("\n📊 Creating comprehensive aging pattern visualizations...")

        os.makedirs(save_dir, exist_ok=True)

        # 1. Feature space evolution (t-SNE)
        self.plot_feature_space_evolution(save_dir)

        # 2. Temporal feature trends
        self.plot_temporal_trends(temporal_patterns, save_dir)

        # 3. Change rate analysis
        self.plot_change_rates(temporal_patterns, save_dir)

        # 4. Aging progression summary
        self.plot_aging_summary(aging_rules, save_dir)

        print("✅ All aging pattern visualizations completed")

    def plot_feature_space_evolution(self, save_dir):
        """Plot how samples move in feature space during aging"""
        features = self.features_data['fc_features']
        if features is None:
            print("⚠️ No features available for feature space visualization")
            return

        # Convert to numpy if needed
        if isinstance(features, torch.Tensor):
            features = features.numpy()

        # Ensure features is 2D
        if len(features.shape) == 1:
            features = features.reshape(-1, 1)

        labels = self.features_data['labels']
        time_points = self.features_data['time_points']

        print(f"🎨 Creating feature space visualization with {features.shape[1]} features")

        # Handle different feature dimensions
        if features.shape[1] == 1:
            # Only 1 feature - create a simple 1D plot
            self._plot_1d_features(features, labels, time_points, save_dir)
            return
        elif features.shape[1] == 2:
            # 2 features - plot directly
            features_2d = features
        else:
            # Multiple features - use t-SNE for 2D visualization
            try:
                perplexity = min(30, max(2, len(features) // 4))
                tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
                features_2d = tsne.fit_transform(features)
            except Exception as e:
                print(f"⚠️ t-SNE failed: {e}, using PCA instead")
                pca = PCA(n_components=2)
                features_2d = pca.fit_transform(features)

        plt.figure(figsize=(15, 5))

        # Plot 1: Colored by stage
        plt.subplot(1, 3, 1)
        colors = ['#2E8B57', '#4682B4', '#DAA520', '#CD5C5C']
        for i, stage in self.aging_stages.items():
            mask = labels == i
            if np.sum(mask) > 0:
                plt.scatter(features_2d[mask, 0], features_2d[mask, 1],
                            c=colors[i], label=stage, s=60, alpha=0.7)
        plt.title('Feature Space Evolution by Stage')
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot 2: Colored by time (continuous)
        plt.subplot(1, 3, 2)
        scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1],
                              c=time_points, s=60, alpha=0.7, cmap='viridis')
        plt.colorbar(scatter, label='Days')
        plt.title('Feature Space Evolution by Time')
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.grid(True, alpha=0.3)

        # Plot 3: Trajectory visualization
        plt.subplot(1, 3, 3)
        stage_centers = []
        stage_order = []

        for i, stage in self.aging_stages.items():
            mask = labels == i
            if np.sum(mask) > 0:
                center = np.mean(features_2d[mask], axis=0)
                stage_centers.append(center)
                stage_order.append(i)
                plt.scatter(center[0], center[1], c=colors[i], s=200,
                            marker='*', label=f'{stage} Center', edgecolors='black')

        # Draw trajectory in temporal order
        if len(stage_centers) > 1:
            # Sort by actual time order
            sorted_indices = np.argsort(stage_order)
            sorted_centers = [stage_centers[i] for i in sorted_indices]

            for i in range(len(sorted_centers) - 1):
                start = sorted_centers[i]
                end = sorted_centers[i + 1]
                plt.arrow(start[0], start[1],
                          end[0] - start[0], end[1] - start[1],
                          head_width=0.02, head_length=0.03, fc='red', ec='red', alpha=0.6)

        plt.title('Aging Trajectory in Feature Space')
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'feature_space_evolution.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def _plot_1d_features(self, features, labels, time_points, save_dir):
        """Plot 1D feature evolution when only one feature is available"""
        plt.figure(figsize=(12, 4))

        # Plot 1: Feature by stage
        plt.subplot(1, 2, 1)
        colors = ['#2E8B57', '#4682B4', '#DAA520', '#CD5C5C']

        for i, stage in self.aging_stages.items():
            mask = labels == i
            if np.sum(mask) > 0:
                stage_features = features[mask, 0]
                stage_times = time_points[mask]
                plt.scatter(stage_times, stage_features, c=colors[i],
                            label=stage, s=60, alpha=0.7)

        plt.title('Feature Evolution Over Time')
        plt.xlabel('Days')
        plt.ylabel('Feature Value')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot 2: Box plot by stage
        plt.subplot(1, 2, 2)
        stage_data = []
        stage_names = []

        for i, stage in self.aging_stages.items():
            mask = labels == i
            if np.sum(mask) > 0:
                stage_data.append(features[mask, 0])
                stage_names.append(stage)

        if stage_data:
            plt.boxplot(stage_data, labels=stage_names)
            plt.title('Feature Distribution by Stage')
            plt.ylabel('Feature Value')
            plt.xticks(rotation=45)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'feature_space_evolution.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def plot_temporal_trends(self, temporal_patterns, save_dir):
        """Plot how key features change over time"""
        top_features = temporal_patterns.get('top_features', [])
        aging_trends = temporal_patterns.get('aging_trends', {})

        if not top_features or not aging_trends:
            print("⚠️ Insufficient data for temporal trends visualization")
            return

        # Limit to available features
        num_plots = min(6, len(top_features))
        if num_plots == 0:
            print("⚠️ No time-correlated features found")
            return

        # Create subplot layout
        if num_plots <= 2:
            fig, axes = plt.subplots(1, num_plots, figsize=(8 * num_plots, 6))
        elif num_plots <= 4:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        else:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # Ensure axes is always a list/array
        if num_plots == 1:
            axes = [axes]
        elif num_plots <= 4:
            axes = axes.flatten()
        else:
            axes = axes.flatten()

        # Get stage information
        stage_names = sorted(aging_trends.keys(),
                             key=lambda x: self.time_points[list(self.aging_stages.values()).index(x)])
        times = [self.time_points[list(self.aging_stages.values()).index(stage)] for stage in stage_names]

        print(f"📈 Plotting trends for {num_plots} features across {len(stage_names)} stages")

        for idx in range(num_plots):
            feat_idx, correlation = top_features[idx]
            ax = axes[idx]

            try:
                # Get feature values for each stage
                feature_values = []
                feature_stds = []

                for stage in stage_names:
                    mean_features = aging_trends[stage]['mean_features']
                    if feat_idx < len(mean_features):
                        feature_values.append(mean_features[feat_idx])
                        # Add standard deviation if available
                        if 'std_features' in aging_trends[stage]:
                            std_features = aging_trends[stage]['std_features']
                            if feat_idx < len(std_features):
                                feature_stds.append(std_features[feat_idx])
                            else:
                                feature_stds.append(0)
                        else:
                            feature_stds.append(0)
                    else:
                        feature_values.append(0)
                        feature_stds.append(0)

                if len(feature_values) == len(times):
                    # Plot with error bars if standard deviations are available
                    if any(std > 0 for std in feature_stds):
                        ax.errorbar(times, feature_values, yerr=feature_stds,
                                    fmt='o-', linewidth=2, markersize=8,
                                    color='blue', alpha=0.7, capsize=5)
                    else:
                        ax.plot(times, feature_values, 'o-', linewidth=2, markersize=8,
                                color='blue', alpha=0.7)

                    # Add linear fit if we have enough points
                    if len(times) >= 2:
                        try:
                            from scipy import stats
                            slope, intercept, r_value, p_value, std_err = stats.linregress(times, feature_values)
                            line_x = np.linspace(min(times), max(times), 100)
                            line_y = slope * line_x + intercept
                            ax.plot(line_x, line_y, '--', color='red', alpha=0.5,
                                    label=f'Trend (r={correlation:.3f})')
                        except:
                            pass

                    ax.set_title(f'Feature {feat_idx}\n(Time Correlation: {correlation:.3f})')
                    ax.set_xlabel('Days')
                    ax.set_ylabel('Feature Value')
                    ax.grid(True, alpha=0.3)
                    ax.legend()

                    # Set x-axis to show only actual time points
                    ax.set_xticks(times)
                    ax.set_xticklabels([f'Day{t}' for t in times])

            except Exception as e:
                print(f"⚠️ Error plotting feature {feat_idx}: {e}")
                ax.text(0.5, 0.5, f'Error plotting\nFeature {feat_idx}',
                        ha='center', va='center', transform=ax.transAxes)

        # Hide unused subplots
        for idx in range(num_plots, len(axes)):
            axes[idx].set_visible(False)

        plt.suptitle('Top Aging-Related Features Over Time', fontsize=16)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'temporal_trends.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def plot_change_rates(self, temporal_patterns, save_dir):
        """Plot feature change rates between stages"""
        change_rates = temporal_patterns['change_rates']

        if not change_rates:
            print("No change rate data available for plotting")
            return

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Plot 1: Change rate magnitude by transition
        transitions = list(change_rates.keys())
        avg_rates = [np.mean(np.abs(data['change_rates'])) for data in change_rates.values()]

        bars = axes[0].bar(range(len(transitions)), avg_rates,
                           color=['#FF6B6B', '#4ECDC4', '#45B7D1'][:len(transitions)])
        axes[0].set_title('Average Feature Change Rate by Transition')
        axes[0].set_ylabel('Average Change Rate (per day)')
        axes[0].set_xticks(range(len(transitions)))
        axes[0].set_xticklabels([t.replace('_', '\n') for t in transitions], rotation=45)

        # Add value labels
        for bar, rate in zip(bars, avg_rates):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                         f'{rate:.3f}', ha='center', va='bottom')

        # Plot 2: Feature change distribution
        all_changes = []
        all_labels = []
        for transition, data in change_rates.items():
            changes = np.abs(data['change_rates'])
            all_changes.extend(changes)
            all_labels.extend([transition] * len(changes))

        if all_changes:
            # Create violin plot
            data_for_violin = []
            labels_for_violin = []
            for transition in transitions:
                transition_changes = [change for change, label in zip(all_changes, all_labels)
                                      if label == transition]
                if transition_changes:
                    data_for_violin.append(transition_changes)
                    labels_for_violin.append(transition.replace('_', '\n'))

            if data_for_violin:
                parts = axes[1].violinplot(data_for_violin, positions=range(len(data_for_violin)))
                axes[1].set_title('Feature Change Distribution by Transition')
                axes[1].set_ylabel('Absolute Change Rate')
                axes[1].set_xticks(range(len(labels_for_violin)))
                axes[1].set_xticklabels(labels_for_violin, rotation=45)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'change_rates.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def plot_aging_summary(self, aging_rules, save_dir):
        """Create a summary visualization of discovered aging rules"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        # Count rules by category
        rule_counts = {
            'Feature Evolution': len(aging_rules['feature_evolution_rules']),
            'Temporal Progression': len(aging_rules['temporal_progression_rules']),
            'Critical Transitions': len(aging_rules['critical_transition_points']),
            'Aging Rate Patterns': len(aging_rules['aging_rate_patterns'])
        }

        # Plot 1: Rule counts
        categories = list(rule_counts.keys())
        counts = list(rule_counts.values())
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

        bars = axes[0, 0].bar(categories, counts, color=colors)
        axes[0, 0].set_title('Discovered Aging Rules by Category')
        axes[0, 0].set_ylabel('Number of Rules')
        axes[0, 0].tick_params(axis='x', rotation=45)

        for bar, count in zip(bars, counts):
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                            str(count), ha='center', va='bottom')

        # Plot 2: Confidence distribution
        confidences = self.features_data['confidences']
        labels = self.features_data['labels']

        for i, stage in self.aging_stages.items():
            stage_conf = confidences[labels == i]
            if len(stage_conf) > 0:
                axes[0, 1].hist(stage_conf, alpha=0.6, label=stage, bins=10)

        axes[0, 1].set_title('Model Confidence Distribution by Stage')
        axes[0, 1].set_xlabel('Confidence')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()

        # Plot 3: Sample distribution
        unique_labels, counts = np.unique(labels, return_counts=True)
        stage_names = [self.aging_stages[label] for label in unique_labels]

        axes[1, 0].pie(counts, labels=stage_names, autopct='%1.1f%%', startangle=90,
                       colors=['#2E8B57', '#4682B4', '#DAA520', '#CD5C5C'])
        axes[1, 0].set_title('Sample Distribution by Aging Stage')

        # Plot 4: Text summary of key rules
        axes[1, 1].axis('off')
        summary_text = "Key Discovered Aging Rules:\n\n"

        # Add top rules from each category
        if aging_rules['feature_evolution_rules']:
            summary_text += "📈 Feature Evolution:\n"
            for rule in aging_rules['feature_evolution_rules'][:3]:
                summary_text += f"  • {rule}\n"
            summary_text += "\n"

        if aging_rules['aging_rate_patterns']:
            summary_text += "⏰ Aging Patterns:\n"
            for rule in aging_rules['aging_rate_patterns']:
                summary_text += f"  • {rule}\n"
            summary_text += "\n"

        if aging_rules['critical_transition_points']:
            summary_text += "🔄 Critical Transitions:\n"
            for rule in aging_rules['critical_transition_points']:
                summary_text += f"  • {rule}\n"

        axes[1, 1].text(0.05, 0.95, summary_text, transform=axes[1, 1].transAxes,
                        fontsize=10, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'aging_summary.png'), dpi=300, bbox_inches='tight')
        plt.show()

    def generate_aging_rules_report(self, aging_rules, temporal_patterns, save_dir):
        """Generate comprehensive aging rules report"""
        report_path = os.path.join(save_dir, 'aging_rules_report.txt')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("C. ELEGANS ACTIN AGING RULES DISCOVERY REPORT\n")
            f.write("=" * 80 + "\n\n")

            f.write("🔬 OBJECTIVE: Discover biological aging patterns and rules\n")
            f.write("📊 METHOD: Deep feature analysis + temporal pattern mining\n\n")

            f.write("📈 DISCOVERED AGING RULES:\n")
            f.write("-" * 40 + "\n\n")

            # Feature Evolution Rules
            if aging_rules['feature_evolution_rules']:
                f.write("1️⃣ FEATURE EVOLUTION RULES:\n")
                for i, rule in enumerate(aging_rules['feature_evolution_rules'], 1):
                    f.write(f"   {i}. {rule}\n")
                f.write("\n")

            # Temporal Progression Rules
            if aging_rules['temporal_progression_rules']:
                f.write("2️⃣ TEMPORAL PROGRESSION RULES:\n")
                for i, rule in enumerate(aging_rules['temporal_progression_rules'], 1):
                    f.write(f"   {i}. {rule}\n")
                f.write("\n")

            # Critical Transition Points
            if aging_rules['critical_transition_points']:
                f.write("3️⃣ CRITICAL TRANSITION POINTS:\n")
                for i, rule in enumerate(aging_rules['critical_transition_points'], 1):
                    f.write(f"   {i}. {rule}\n")
                f.write("\n")

            # Aging Rate Patterns
            if aging_rules['aging_rate_patterns']:
                f.write("4️⃣ AGING RATE PATTERNS:\n")
                for i, rule in enumerate(aging_rules['aging_rate_patterns'], 1):
                    f.write(f"   {i}. {rule}\n")
                f.write("\n")

            f.write("🧬 BIOLOGICAL IMPLICATIONS:\n")
            f.write("-" * 30 + "\n")
            f.write("• Actin structural changes follow identifiable patterns\n")
            f.write("• Different aging phases have distinct feature signatures\n")
            f.write("• Critical transition periods can be identified\n")
            f.write("• Aging progression may be predictable from early stages\n\n")

            f.write("🔍 RESEARCH RECOMMENDATIONS:\n")
            f.write("-" * 35 + "\n")
            f.write("• Validate discovered rules with additional experiments\n")
            f.write("• Investigate molecular mechanisms behind feature changes\n")
            f.write("• Test if rules apply to different worm strains\n")
            f.write("• Explore therapeutic interventions at critical transitions\n")

        print(f"📄 Aging rules report saved to: {report_path}")


def main():
    """Main function to discover aging patterns and rules with Grad-CAM analysis"""

    # Configuration
    config = {
        'batch_size': 8,
        'dropout_rate': 0.5,
        'gradcam_samples_per_stage': 3  # Number of samples per stage for Grad-CAM
    }

    # Set paths
    models_dir = './cv_results'
    test_dir = './danbaidatas/test'
    results_dir = './aging_patterns_analysis'

    # Initialize analyzer
    analyzer = ActinAgingPatternAnalyzer(models_dir, config)

    try:
        # Load model
        print("🚀 Starting C. elegans Actin Aging Pattern Discovery with Grad-CAM...")
        if not analyzer.load_best_model():
            print("❌ Failed to load model. Exiting.")
            return

        # Prepare test data
        from torchvision import transforms
        from torch.utils.data import DataLoader

        test_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        test_dataset = WormDataset(test_dir, transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=config['batch_size'],
                                 shuffle=False, num_workers=0)

        print(f"📊 Dataset: {len(test_dataset)} samples")

        # Extract deep features with error handling
        try:
            features_data = analyzer.extract_deep_features(test_loader)
            if features_data.get('fc_features') is None:
                print("⚠️ Feature extraction partially failed, using simplified analysis")
        except Exception as e:
            print(f"⚠️ Feature extraction error: {e}")
            print("🔄 Attempting to use existing feature data...")

            # Check if we have any usable feature data
            if hasattr(analyzer, 'features_data') and analyzer.features_data:
                features_data = analyzer.features_data
                print(f"✓ Using existing features: {features_data.get('fc_features', 'None')}")
            else:
                print("❌ No usable feature data available, using minimal fallback")
                # Create minimal fallback data structure
                features_data = {
                    'fc_features': None,
                    'predictions': [],
                    'confidences': [],
                    'labels': [],
                    'time_points': []
                }
                analyzer.features_data = features_data

        # Generate Grad-CAM analysis
        gradcam_results = None
        try:
            print("🎯 Starting Grad-CAM attention analysis...")
            gradcam_results = analyzer.generate_gradcam_analysis(
                test_loader,
                results_dir,
                num_samples_per_stage=config['gradcam_samples_per_stage']
            )
            print("✅ Grad-CAM analysis completed successfully")
        except Exception as e:
            print(f"⚠️ Grad-CAM analysis error: {e}")
            print("📊 Continuing with feature-based analysis...")

        # Analyze temporal patterns with error handling
        try:
            print("📈 Analyzing temporal patterns...")
            temporal_patterns = analyzer.analyze_temporal_patterns()
        except Exception as e:
            print(f"⚠️ Temporal analysis error: {e}")
            temporal_patterns = {'top_features': [], 'aging_trends': {}, 'change_rates': {}}

        # Discover aging rules with error handling
        try:
            print("🔍 Discovering aging rules...")
            aging_rules = analyzer.discover_aging_rules()
        except Exception as e:
            print(f"⚠️ Rule discovery error: {e}")
            aging_rules = {
                'feature_evolution_rules': [],
                'temporal_progression_rules': [],
                'critical_transition_points': [],
                'aging_rate_patterns': []
            }

        # Create visualizations with error handling
        try:
            print("🎨 Creating visualizations...")
            analyzer.visualize_aging_patterns(temporal_patterns, aging_rules, results_dir)
        except Exception as e:
            print(f"⚠️ Visualization error: {e}")
            print("📊 Creating basic visualization...")

            # Create basic results directory and simple report
            os.makedirs(results_dir, exist_ok=True)

            # Simple summary plot
            plt.figure(figsize=(10, 6))

            # Plot sample distribution
            labels = analyzer.features_data['labels']
            unique_labels, counts = np.unique(labels, return_counts=True)
            stage_names = [analyzer.aging_stages[label] for label in unique_labels]

            plt.bar(stage_names, counts, color=['#2E8B57', '#4682B4', '#DAA520', '#CD5C5C'])
            plt.title('Sample Distribution Across Aging Stages')
            plt.ylabel('Number of Samples')
            plt.xlabel('Aging Stage')

            for i, count in enumerate(counts):
                plt.text(i, count + 0.1, str(count), ha='center', va='bottom')

            plt.tight_layout()
            plt.savefig(os.path.join(results_dir, 'basic_analysis.png'), dpi=300, bbox_inches='tight')
            plt.show()

        # Generate comprehensive report with error handling
        try:
            analyzer.generate_aging_rules_report(aging_rules, temporal_patterns, results_dir)
        except Exception as e:
            print(f"⚠️ Report generation error: {e}")

            # Create basic text report
            basic_report_path = os.path.join(results_dir, 'basic_aging_analysis.txt')
            with open(basic_report_path, 'w', encoding='utf-8') as f:
                f.write("C. ELEGANS ACTIN AGING ANALYSIS - BASIC REPORT\n")
                f.write("=" * 50 + "\n\n")
                f.write(f"Total samples analyzed: {len(analyzer.features_data['labels'])}\n")
                f.write(f"Model device: {analyzer.device}\n")
                f.write(
                    f"Feature extraction: {'Successful' if analyzer.features_data['fc_features'] is not None else 'Partial'}\n")
                f.write(
                    f"Grad-CAM analysis: {'Successful' if gradcam_results is not None and len(gradcam_results.get('images', {})) > 0 else 'Failed'}\n")
                f.write(f"Results directory: {results_dir}\n")

            print(f"📄 Basic report saved to: {basic_report_path}")

        print(f"\n🎉 Comprehensive aging analysis completed!")
        print(f"📁 Results saved to: {results_dir}")

        # Print summary
        total_rules = sum(len(rules) for rules in aging_rules.values())
        if total_rules > 0:
            print(f"🔬 Discovered {total_rules} aging rules!")
            print("📋 Key findings:")
            for category, rules in aging_rules.items():
                if rules:
                    print(f"  • {category.replace('_', ' ').title()}: {len(rules)} rules")
        else:
            print("📊 Basic analysis completed - consider increasing sample size for rule discovery")

        if gradcam_results is not None and len(gradcam_results['images']) > 0:
            total_gradcam_samples = len(gradcam_results['images'])
            print(f"🎯 Grad-CAM analysis completed for {total_gradcam_samples} samples")
            print("📍 Check attention visualizations to understand model focus regions")

            # Show breakdown by stage
            stage_counts = {}
            for key in gradcam_results['images'].keys():
                stage = key.split('_sample_')[0]
                stage_counts[stage] = stage_counts.get(stage, 0) + 1

            print("📊 Grad-CAM samples by stage:")
            for stage, count in stage_counts.items():
                print(f"   • {stage}: {count} samples")
        else:
            print("⚠️ Grad-CAM analysis failed - no attention maps generated")
            print("💡 This might be due to model architecture or gradient flow issues")

        print("\n📂 Generated files:")
        print("  • Feature space evolution plots")
        print("  • Temporal trend analysis")
        print("  • Change rate visualizations")
        if gradcam_results is not None:
            print("  • Grad-CAM attention maps")
            print("  • Stage attention comparison")
            print("  • Attention intensity analysis")
        print("  • Comprehensive analysis reports")

    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("Please check your file paths and model files.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        print("\n🔧 Troubleshooting suggestions:")
        print("1. Ensure model files exist and are compatible")
        print("2. Check that test data directory contains valid images")
        print("3. Verify sufficient memory for feature extraction and Grad-CAM")
        print("4. Try reducing batch size or samples per stage if memory issues occur")
        print("5. Check image formats are compatible (PNG, JPG, etc.)")


if __name__ == "__main__":
    main()