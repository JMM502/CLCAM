#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced C. elegans GradCAM Analysis System with Category Average Heatmaps
Combines the enhanced model from the first code with standardization analysis from the second code
"""

import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import json
import datetime
from tqdm import tqdm
from collections import defaultdict
from scipy.interpolate import interp1d
from scipy.ndimage import binary_fill_holes
import glob
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# Global Configuration
# ============================================================================
SEED = 42
BG_SIZE = 900  # Output canvas size
MASK_TH = 0  # Grayscale > MASK_TH considered as worm
MIN_AREA = 0  # Minimum contour area filter


def set_seed(seed=SEED):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# ============================================================================
# Model Components (from first code)
# ============================================================================
class WormContrastiveLearning(nn.Module):
    """Contrastive learning module."""

    def __init__(self, feature_dim=512, projection_dim=128, temperature=0.5):
        super(WormContrastiveLearning, self).__init__()

        self.projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.GroupNorm(16, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim // 2, projection_dim)
        )
        self.temperature = temperature

    def forward(self, features):
        projections = self.projection(features)
        projections = F.normalize(projections, p=2, dim=1)
        return projections


class EnhancedContrastiveAttentionModulator(nn.Module):
    """Enhanced contrastive-guided attention modulator."""

    def __init__(self, channels, projection_dim=128, intermediate_dim=16):
        super(EnhancedContrastiveAttentionModulator, self).__init__()

        self.channels = channels
        self.projection_dim = projection_dim
        self.intermediate_dim = intermediate_dim

        self.contrastive_to_channel_attention = nn.Sequential(
            nn.Linear(projection_dim, intermediate_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(intermediate_dim, channels),
            nn.Sigmoid()
        )

        self.global_modulation_strength = nn.Parameter(torch.tensor(0.5))
        self.channel_modulation_sensitivity = nn.Parameter(torch.ones(channels) * 0.3)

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

        self.adaptive_fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, 2, kernel_size=1),
            nn.Softmax(dim=1)
        )

    def forward(self, features, contrastive_features=None, training_progress=0.0):
        batch_size, channels, height, width = features.shape

        channel_weights = self.channel_attention(features)
        spatial_input = torch.mean(features, dim=1, keepdim=True)
        spatial_weights = self.spatial_attention(spatial_input)

        channel_attended = features * channel_weights
        spatial_attended = features * spatial_weights

        fusion_weights = self.adaptive_fusion(features)
        base_attended = (fusion_weights[:, 0:1] * channel_attended +
                         fusion_weights[:, 1:2] * spatial_attended)

        if contrastive_features is not None:
            channel_modulation_weights = self.contrastive_to_channel_attention(contrastive_features)
            global_strength = torch.tanh(self.global_modulation_strength)
            progress_factor = 1.0 + training_progress * 0.5
            adaptive_global_strength = global_strength * progress_factor
            channel_sensitivity = torch.sigmoid(self.channel_modulation_sensitivity)

            channel_modulation_weights = channel_modulation_weights.view(batch_size, channels, 1, 1)
            channel_sensitivity = channel_sensitivity.view(1, channels, 1, 1)

            modulated_features = base_attended * (
                    1 + adaptive_global_strength * channel_sensitivity * channel_modulation_weights
            )

            attention_info = {
                'channel_weights': channel_weights,
                'spatial_weights': spatial_weights,
                'fusion_weights': fusion_weights,
                'channel_modulation_weights': channel_modulation_weights,
                'contrastive_guided': True
            }
        else:
            modulated_features = base_attended
            attention_info = {
                'channel_weights': channel_weights,
                'spatial_weights': spatial_weights,
                'fusion_weights': fusion_weights,
                'contrastive_guided': False
            }

        residual_weight = 0.15 + 0.1 * training_progress
        final_features = modulated_features + residual_weight * features

        return final_features, attention_info


class EnhancedContrastiveWormClassifier(nn.Module):
    """Enhanced C. elegans lifespan classifier."""

    def __init__(self, num_classes=2, pretrained=True, projection_dim=128,
                 temperature=0.5, intermediate_dim=16):
        super(EnhancedContrastiveWormClassifier, self).__init__()

        self.backbone = models.efficientnet_b3(pretrained=pretrained)
        feature_dim = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        self.attention_modulator = EnhancedContrastiveAttentionModulator(
            channels=feature_dim,
            projection_dim=projection_dim,
            intermediate_dim=intermediate_dim
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.feature_pyramid = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(feature_dim, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten()
        )

        multiscale_dim = 256 * 16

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

        self.classifier = nn.Linear(512, num_classes)

        self.contrastive_module = WormContrastiveLearning(
            feature_dim=512,
            projection_dim=projection_dim,
            temperature=temperature
        )

        self.current_epoch = 0
        self.total_epochs = 200

    def set_training_progress(self, epoch, total_epochs):
        self.current_epoch = epoch
        self.total_epochs = total_epochs

    def forward(self, x, return_features=False, return_projections=False, return_attention=False):
        # Extract backbone features
        features = self.backbone.features(x)

        # Store original features for Grad-CAM
        self.features = features

        training_progress = min(self.current_epoch / self.total_epochs, 1.0)

        # Initial feature processing
        temp_global = self.global_pool(features).flatten(1)
        temp_multiscale = self.feature_pyramid(features)
        temp_combined = torch.cat([temp_global, temp_multiscale], dim=1)
        temp_integrated = self.feature_integration(temp_combined)
        contrastive_projections = self.contrastive_module(temp_integrated)

        # Enhanced attention modulation
        enhanced_features, attention_info = self.attention_modulator(
            features, contrastive_projections, training_progress
        )

        # Final processing
        global_features = self.global_pool(enhanced_features).flatten(1)
        multiscale_features = self.feature_pyramid(enhanced_features)
        combined_features = torch.cat([global_features, multiscale_features], dim=1)
        integrated_features = self.feature_integration(combined_features)

        logits = self.classifier(integrated_features)
        final_projections = self.contrastive_module(integrated_features)

        outputs = [logits]
        if return_features:
            outputs.append(integrated_features)
        if return_projections:
            outputs.append(final_projections)
        if return_attention:
            outputs.append(attention_info)

        return outputs[0] if len(outputs) == 1 else tuple(outputs)


# ============================================================================
# Dataset Definition
# ============================================================================
class WormDataset(torch.utils.data.Dataset):
    """Dataset class for C. elegans lifespan classification."""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.classes = ["long", "short"]
        self.samples = []
        self.transform = transform

        print(f"Loading dataset from directory: {root_dir}")

        if not os.path.exists(root_dir):
            print(f"Warning: Directory {root_dir} does not exist!")
            return

        for cls in self.classes:
            original_dir = os.path.join(root_dir, cls, "straighten")

            if not os.path.isdir(original_dir):
                print(f"Directory {original_dir} does not exist, skipping class {cls}.")
                continue

            file_list = os.listdir(original_dir)
            print(f"Found {len(file_list)} files in {original_dir}")

            for file_name in file_list:
                o_path = os.path.join(original_dir, file_name)
                if os.path.isfile(o_path):
                    self.samples.append((o_path, cls))

        print(f"Total loaded samples: {len(self.samples)}")
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        o_path, cls = self.samples[index]
        o_img = Image.open(o_path).convert("RGB")

        if self.transform:
            o_img = self.transform(o_img)

        label = self.class_to_idx[cls]
        return o_img, label, o_path


# ============================================================================
# GradCAM Implementation
# ============================================================================
class GradCAM:
    """GradCAM implementation for model interpretation."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []

        self.hook_layers()

    def hook_layers(self):
        """Register forward and backward hooks."""

        def backward_hook(module, grad_input, grad_output):
            if len(grad_output) > 0:
                self.gradients = grad_output[0]

        def forward_hook(module, input, output):
            self.activations = output

        forward_handle = self.target_layer.register_forward_hook(forward_hook)
        backward_handle = self.target_layer.register_full_backward_hook(backward_hook)

        self.hooks.extend([forward_handle, backward_handle])

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def generate_cam(self, input_image, class_idx=None):
        """Generate Grad-CAM for the input image."""
        self.model.eval()

        if not input_image.requires_grad:
            input_image.requires_grad_(True)

        output = self.model(input_image)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()

        if isinstance(class_idx, int):
            class_score = output[0, class_idx]
        else:
            class_score = output[:, class_idx]

        class_score.backward(retain_graph=True)

        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            print("Warning: No gradients or activations captured")
            return np.zeros((224, 224))

        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = cam.squeeze()
        if cam.numel() > 1:
            cam = cam / (torch.max(cam) + 1e-7)
        else:
            cam = torch.zeros_like(cam)

        return cam.detach().cpu().numpy()


# ============================================================================
# Mask and Standardization Functions (from second code)
# ============================================================================
def robust_mask(img, th=MASK_TH):
    """Generate mask for preprocessed foreground images"""
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().numpy()
    if img.ndim == 4:
        img = img[0]
    if img.ndim == 3 and img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))

    if img.max() <= 1.0:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)

    if img.ndim == 3:
        binary = np.any(img > th, axis=2).astype(np.uint8) * 255
    else:
        binary = (img > th).astype(np.uint8) * 255

    if np.sum(binary) == 0:
        print("Warning: No foreground pixels detected")
        return binary

    filled = binary_fill_holes(binary > 0).astype(np.uint8) * 255

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel_close)

    final_filled = binary_fill_holes(closed > 0).astype(np.uint8) * 255

    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    final_mask = cv2.morphologyEx(final_filled, cv2.MORPH_DILATE, kernel_dilate)

    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) < MIN_AREA:
            return np.zeros_like(final_mask)

        clean_mask = np.zeros_like(final_mask)
        cv2.fillPoly(clean_mask, [largest_contour], 255)

        final_mask = binary_fill_holes(clean_mask > 0).astype(np.uint8) * 255

    return final_mask


def precise_worm_geometry(mask):
    """Extract worm centerline geometry information"""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None, None

    main = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(main) < MIN_AREA:
        return None, None, None

    y_min, y_max = np.min(main[:, :, 1]), np.max(main[:, :, 1])
    rows, xcs, widths = [], [], []

    for y in range(int(y_min), int(y_max) + 1):
        xs = []
        for i in range(len(main)):
            (x1, y1), (x2, y2) = main[i, 0], main[(i + 1) % len(main), 0]
            if y1 == y2:
                continue
            if min(y1, y2) <= y <= max(y1, y2):
                xi = x1 + (x2 - x1) * (y - y1) / (y2 - y1)
                xs.append(xi)

        if xs:
            xmin, xmax = min(xs), max(xs)
            rows.append(y)
            xcs.append((xmin + xmax) / 2)
            widths.append(xmax - xmin)

    if len(rows) < 2:
        return None, None, None

    return np.array(rows), np.array(xcs), np.array(widths)


def load_template(template_path):
    """Load standard template"""
    try:
        template_data = np.load(template_path, allow_pickle=True).item()
        return template_data['length'], template_data['widths'], template_data['max_width']
    except Exception as e:
        print(f"Error loading template: {e}")
        return None, None, None


def standardize_heatmap(heatmap, mask, L_template, W_template, W_max):
    """Standardize heatmap to template size"""
    if isinstance(heatmap, torch.Tensor):
        heatmap = heatmap.cpu().numpy()

    if heatmap.shape != mask.shape:
        heatmap = cv2.resize(heatmap, (mask.shape[1], mask.shape[0]))

    rows, xcs, wds = precise_worm_geometry(mask)
    if rows is None:
        return None

    t_tgt = np.linspace(0, 1, L_template)
    t_orig = np.linspace(0, 1, len(rows))

    interp_y = interp1d(t_orig, rows, kind='linear', fill_value="extrapolate")
    interp_x = interp1d(t_orig, xcs, kind='linear', fill_value="extrapolate")
    interp_w = interp1d(t_orig, wds, kind='linear', fill_value="extrapolate")

    y_s = interp_y(t_tgt)
    x_s = interp_x(t_tgt)
    w_s = interp_w(t_tgt)

    heatmap_std = np.zeros((L_template, W_max), dtype=np.float32)

    for i in range(L_template):
        y, xc, w_orig = y_s[i], x_s[i], w_s[i]
        w_tgt = W_template[i]

        if np.isnan(y) or np.isnan(xc) or w_orig <= 0 or w_tgt <= 0:
            continue

        x0 = max(0, int(xc - w_orig / 2))
        x1 = min(heatmap.shape[1], int(xc + w_orig / 2))
        if x1 <= x0:
            continue

        y0, y1 = int(np.floor(y)), int(np.ceil(y))
        stripe0 = heatmap[y0, x0:x1] if 0 <= y0 < heatmap.shape[0] else None
        stripe1 = heatmap[y1, x0:x1] if 0 <= y1 < heatmap.shape[0] else None

        if stripe0 is None and stripe1 is None:
            continue

        alpha = y - np.floor(y)
        if stripe0 is not None and stripe1 is not None:
            stripe = (1 - alpha) * stripe0 + alpha * stripe1
        else:
            stripe = stripe0 if stripe0 is not None else stripe1

        w_i = max(1, int(round(w_tgt)))
        if len(stripe) > 0:
            if stripe.ndim > 1:
                stripe = stripe.flatten()

            if len(stripe) == 1:
                stripe_r = np.full(w_i, stripe[0])
            else:
                x_old = np.linspace(0, 1, len(stripe))
                x_new = np.linspace(0, 1, w_i)
                stripe_r = np.interp(x_new, x_old, stripe)

            stripe_r = np.asarray(stripe_r)
            if stripe_r.ndim == 0:
                stripe_r = np.array([stripe_r])

            xs = (W_max - w_i) // 2
            end_idx = min(xs + w_i, W_max)
            stripe_len = min(len(stripe_r), end_idx - xs)
            if stripe_len > 0:
                heatmap_std[i, xs:xs + stripe_len] = stripe_r[:stripe_len]

    bg = np.zeros((BG_SIZE, BG_SIZE), dtype=np.float32)
    y0 = (BG_SIZE - L_template) // 2
    x0 = (BG_SIZE - W_max) // 2
    bg[y0:y0 + L_template, x0:x0 + W_max] = heatmap_std

    return bg


def denormalize_image(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """Denormalize image tensor"""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)

    if tensor.is_cuda:
        mean = mean.cuda()
        std = std.cuda()

    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0, 1)
    return tensor


# ============================================================================
# Main Analysis Function
# ============================================================================
def analyze_gradcam_with_categories(model_path, test_data_path, template_path, device, output_dir):
    """Main GradCAM analysis function with category average heatmaps"""

    print(f"\n{'=' * 80}")
    print(f"Starting Enhanced GradCAM Analysis with Category Average Heatmaps")
    print(f"{'=' * 80}")
    print(f"Model path: {model_path}")
    print(f"Test data path: {test_data_path}")
    print(f"Template path: {template_path}")
    print(f"Output directory: {output_dir}")

    # Create output directory structure
    subdirs = [
        "individual_gradcam",  # Individual GradCAM results
        "category_average_gradcam",  # Category average heatmaps
        "analysis_visualizations",  # Additional visualizations
        "masks"  # Individual masks
    ]

    categories = ["long_correct", "long_incorrect", "short_correct", "short_incorrect"]

    for subdir in subdirs:
        if subdir == "category_average_gradcam" or subdir == "analysis_visualizations":
            os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
        else:
            for category in categories:
                os.makedirs(os.path.join(output_dir, subdir, category), exist_ok=True)

    # Load template if provided
    if template_path and os.path.exists(template_path):
        print("\nLoading standard template...")
        template_data = load_template(template_path)
        if template_data[0] is None:
            print(f"Warning: Could not load template from {template_path}")
            use_standardization = False
        else:
            L_template, W_template, W_max = template_data
            print(f"Template parameters: Length={L_template}, Max width={W_max}")
            use_standardization = True
    else:
        print("No template provided, skipping standardization")
        use_standardization = False

    # Load model
    print("\nLoading model...")
    model = EnhancedContrastiveWormClassifier(
        num_classes=2,
        pretrained=False,
        projection_dim=128,
        temperature=0.5,
        intermediate_dim=16
    ).to(device)

    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            elif 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
        else:
            model = checkpoint
        print("Model weights loaded successfully!")
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    model.eval()

    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((900, 900)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Load dataset
    print("\nLoading dataset...")
    dataset = WormDataset(test_data_path, transform=transform)
    if len(dataset) == 0:
        print("Error: Dataset is empty!")
        return

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    print(f"Dataset size: {len(dataset)}")

    # Initialize GradCAM
    print("\nInitializing GradCAM...")
    target_layer = model.backbone.features[-1]  # Last layer of EfficientNet features
    gradcam = GradCAM(model, target_layer)

    # Category data collection
    class_names = ["long", "short"]
    category_heatmaps = {category: [] for category in categories}
    category_counts = {category: 0 for category in categories}

    # Statistics
    stats = {
        'total_images': 0,
        'mask_failures': 0,
        'standardization_failures': 0,
        'predictions': {'correct': 0, 'incorrect': 0}
    }

    print(f"\nProcessing images...")

    try:
        for idx, (images, labels, image_paths) in enumerate(tqdm(dataloader, desc="Processing")):
            stats['total_images'] += 1
            images, labels = images.to(device), labels.to(device)

            # Get prediction
            with torch.no_grad():
                outputs = model(images)
                probabilities = F.softmax(outputs, dim=1)
                pred_class = torch.argmax(probabilities, dim=1).item()

            true_class = labels.item()
            image_path = image_paths[0]
            image_name = os.path.basename(image_path).split('.')[0]

            # Determine category
            true_class_name = class_names[true_class]
            is_correct = pred_class == true_class
            category = f"{true_class_name}_{'correct' if is_correct else 'incorrect'}"
            category_counts[category] += 1

            if is_correct:
                stats['predictions']['correct'] += 1
            else:
                stats['predictions']['incorrect'] += 1

            # Generate GradCAM
            cam = gradcam.generate_cam(images, pred_class)

            # Resize CAM to 900x900
            cam_resized = cv2.resize(cam, (900, 900))

            # Generate mask
            denorm_image = denormalize_image(images[0].cpu())
            mask = robust_mask(denorm_image)

            if np.sum(mask) == 0:
                print(f"Warning: Mask generation failed for {image_name}")
                stats['mask_failures'] += 1
                continue

            # Apply mask to CAM
            mask_float = mask.astype(np.float32) / 255.0
            cam_masked = cam_resized * mask_float

            # Save individual GradCAM
            cam_normalized = (cam_masked * 255).astype(np.uint8)
            cam_colored = cv2.applyColorMap(cam_normalized, cv2.COLORMAP_JET)
            individual_path = os.path.join(output_dir, "individual_gradcam", category, f"{image_name}_gradcam.png")
            cv2.imwrite(individual_path, cam_colored)

            # Save mask
            mask_path = os.path.join(output_dir, "masks", category, f"{image_name}_mask.png")
            cv2.imwrite(mask_path, mask)

            # Standardize if template is available
            if use_standardization:
                standardized_heatmap = standardize_heatmap(cam_masked, mask, L_template, W_template, W_max)

                if standardized_heatmap is not None:
                    category_heatmaps[category].append(standardized_heatmap)
                else:
                    print(f"Warning: Standardization failed for {image_name}")
                    stats['standardization_failures'] += 1
                    # Use non-standardized version
                    category_heatmaps[category].append(cam_masked)
            else:
                # No standardization, use masked CAM directly
                category_heatmaps[category].append(cam_masked)

    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")
    except Exception as e:
        print(f"Error during processing: {e}")
        import traceback
        traceback.print_exc()
    finally:
        gradcam.remove_hooks()

    # Calculate and save category average heatmaps
    print(f"\n{'=' * 60}")
    print("Calculating category average heatmaps...")
    print(f"{'=' * 60}")

    avg_heatmaps = {}

    for category, heatmaps in category_heatmaps.items():
        if heatmaps:
            print(f"\n{category}: {len(heatmaps)} images")

            # Calculate average
            avg_heatmap = np.mean(heatmaps, axis=0)
            avg_heatmaps[category] = avg_heatmap

            # Normalize for visualization
            if avg_heatmap.max() > 0:
                avg_heatmap_norm = avg_heatmap / avg_heatmap.max()
            else:
                avg_heatmap_norm = avg_heatmap

            avg_normalized = (avg_heatmap_norm * 255).astype(np.uint8)

            # Save colored version
            heatmap_colored = cv2.applyColorMap(avg_normalized, cv2.COLORMAP_JET)
            avg_path = os.path.join(output_dir, "category_average_gradcam", f"{category}_average.png")
            cv2.imwrite(avg_path, heatmap_colored)

            # Save raw grayscale version
            raw_path = os.path.join(output_dir, "category_average_gradcam", f"{category}_average_raw.png")
            cv2.imwrite(raw_path, avg_normalized)

            # Calculate statistics
            mean_activation = np.mean(avg_heatmap)
            max_activation = np.max(avg_heatmap)
            std_activation = np.std(avg_heatmap)

            print(f"  - Mean activation: {mean_activation:.4f}")
            print(f"  - Max activation: {max_activation:.4f}")
            print(f"  - Std activation: {std_activation:.4f}")
        else:
            print(f"\n{category}: No valid heatmaps")

    # Create comparison visualization
    if len(avg_heatmaps) == 4:
        print("\nCreating comparison visualization...")
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))

        titles = {
            'long_correct': 'Long-lived (Correct)',
            'long_incorrect': 'Long-lived (Incorrect)',
            'short_correct': 'Short-lived (Correct)',
            'short_incorrect': 'Short-lived (Incorrect)'
        }

        positions = {
            'long_correct': (0, 0),
            'long_incorrect': (0, 1),
            'short_correct': (1, 0),
            'short_incorrect': (1, 1)
        }

        for category, avg_heatmap in avg_heatmaps.items():
            row, col = positions[category]

            # Normalize for display
            if avg_heatmap.max() > 0:
                display_heatmap = avg_heatmap / avg_heatmap.max()
            else:
                display_heatmap = avg_heatmap

            im = axes[row, col].imshow(display_heatmap, cmap='jet', aspect='auto')
            axes[row, col].set_title(titles[category], fontsize=14)
            axes[row, col].axis('off')
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)

        plt.suptitle('Average GradCAM Heatmaps by Category', fontsize=16)
        plt.tight_layout()
        comparison_path = os.path.join(output_dir, "analysis_visualizations", "category_comparison.png")
        plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
        plt.close()

    # Save statistics
    final_stats = {
        'dataset_info': {
            'total_images': stats['total_images'],
            'mask_failures': stats['mask_failures'],
            'standardization_failures': stats['standardization_failures'] if use_standardization else 'N/A'
        },
        'predictions': stats['predictions'],
        'category_counts': category_counts,
        'category_heatmap_counts': {k: len(v) for k, v in category_heatmaps.items()},
        'model_path': model_path,
        'test_data_path': test_data_path,
        'template_used': template_path if use_standardization else 'None',
        'timestamp': datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    }

    with open(os.path.join(output_dir, "analysis_stats.json"), 'w') as f:
        json.dump(final_stats, f, indent=4)

    # Print summary
    print(f"\n{'=' * 80}")
    print("Analysis Complete!")
    print(f"{'=' * 80}")
    print(f"Results saved to: {output_dir}")
    print(f"\nSummary:")
    print(f"  - Total images processed: {stats['total_images']}")
    print(f"  - Correct predictions: {stats['predictions']['correct']}")
    print(f"  - Incorrect predictions: {stats['predictions']['incorrect']}")
    print(f"  - Accuracy: {stats['predictions']['correct'] / stats['total_images']:.4f}")
    print(f"\nCategory counts:")
    for category, count in category_counts.items():
        heatmap_count = len(category_heatmaps[category])
        print(f"  - {category}: {count} images ({heatmap_count} valid heatmaps)")

    return final_stats


# ============================================================================
# Helper Functions
# ============================================================================
def find_model_file(base_dir="."):
    """Automatically find model file"""
    possible_patterns = [
        "best_model_acc_20250701_153029.pth"
    ]

    for pattern in possible_patterns:
        files = glob.glob(os.path.join(base_dir, pattern))
        if files:
            # Sort by modification time and return the most recent
            files.sort(key=os.path.getmtime, reverse=True)
            return files[0]

    return None


def find_test_data_path(base_dir="."):
    """Automatically find test data path"""
    possible_paths = [
        os.path.join(base_dir, "day3", "test"),
        os.path.join(base_dir, "test"),
        os.path.join(base_dir, "Day3", "test"),
        os.path.join(base_dir, "data", "day3", "test"),
    ]

    for path in possible_paths:
        if os.path.exists(path):
            long_dir = os.path.join(path, "long", "straighten")
            short_dir = os.path.join(path, "short", "straighten")
            if os.path.exists(long_dir) and os.path.exists(short_dir):
                return path

    return None


# ============================================================================
# Main Function
# ============================================================================
def main():
    """Main function"""
    print("=" * 80)
    print("Enhanced C. elegans GradCAM Analysis with Category Average Heatmaps")
    print("=" * 80)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Find files automatically
    model_path = find_model_file()
    if model_path is None:
        print("Error: No model file found!")
        print("Please ensure a .pth model file exists in the current directory")
        return

    test_data_path = find_test_data_path()
    if test_data_path is None:
        print("Error: Test data directory not found!")
        return

    # Optional: template file
    template_path = "template.npy" if os.path.exists("template.npy") else None

    print(f"\nConfiguration:")
    print(f"  Model file: {model_path}")
    print(f"  Test data: {test_data_path}")
    print(f"  Template: {template_path if template_path else 'None (no standardization)'}")

    # Create output directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"enhanced_gradcam_analysis_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    try:
        # Run analysis
        stats = analyze_gradcam_with_categories(
            model_path=model_path,
            test_data_path=test_data_path,
            template_path=template_path,
            device=device,
            output_dir=output_dir
        )

        if stats:
            print(f"\n{'=' * 80}")
            print("All processing completed successfully!")
            print(f"{'=' * 80}")
            print(f"\nOutput files:")
            print(f"  1. Individual GradCAMs: {output_dir}/individual_gradcam/")
            print(f"  2. Category averages: {output_dir}/category_average_gradcam/")
            print(f"  3. Visualizations: {output_dir}/analysis_visualizations/")
            print(f"  4. Masks: {output_dir}/masks/")
            print(f"  5. Statistics: {output_dir}/analysis_stats.json")

    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()