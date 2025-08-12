#This script can be used to predict "long" or "short" for images.

# !/usr/bin/env python3

import os
import time
import random
import argparse
import datetime
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.manifold import TSNE

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')
sns.set_palette("husl")


class WormContrastiveLearning(nn.Module):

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

    def contrastive_loss(self, projections, labels):
        batch_size = projections.shape[0]
        mask = torch.eq(labels.unsqueeze(0), labels.unsqueeze(1)).float()
        mask = mask - torch.eye(batch_size, device=projections.device)

        similarity = torch.matmul(projections, projections.t()) / self.temperature
        positive_sum = torch.exp(similarity) * mask
        positive_mask = (mask.sum(1) > 0).float()

        denominator = torch.exp(similarity).sum(1) - torch.exp(similarity).diag()
        losses = -torch.log(positive_sum.sum(1) / denominator + 1e-8) * positive_mask

        return losses.sum() / (positive_mask.sum() + 1e-8)


class EnhancedContrastiveAttentionModulator(nn.Module):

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

        residual_weight = 0.15 + 0.1 * training_progress
        final_features = modulated_features + residual_weight * features

        return final_features, attention_info


class EnhancedContrastiveWormClassifier(nn.Module):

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
        features = self.backbone.features(x)

        training_progress = min(self.current_epoch / self.total_epochs, 1.0)

        temp_global = self.global_pool(features).flatten(1)
        temp_multiscale = self.feature_pyramid(features)
        temp_combined = torch.cat([temp_global, temp_multiscale], dim=1)
        temp_integrated = self.feature_integration(temp_combined)
        contrastive_projections = self.contrastive_module(temp_integrated)

        enhanced_features, attention_info = self.attention_modulator(
            features, contrastive_projections, training_progress
        )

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


class WormDataset(data.Dataset):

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
                    self.samples.append((o_path, cls, file_name))

        print(f"Total loaded samples: {len(self.samples)}")
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        o_path, cls, file_name = self.samples[index]
        o_img = Image.open(o_path).convert("RGB")

        original_img_info = {
            'path': o_path,
            'size': o_img.size,
            'filename': file_name
        }

        if self.transform:
            o_img = self.transform(o_img)

        label = self.class_to_idx[cls]
        return o_img, label, original_img_info


def custom_collate_fn(batch):
    images, labels, img_infos = zip(*batch)

    images = torch.stack(images, 0)
    labels = torch.tensor(labels)
    img_infos = list(img_infos)

    return images, labels, img_infos


class ModelTestEvaluator:

    def __init__(self, model_path: str, data_path: str, device: str = 'auto',
                 batch_size: int = 16, num_workers: int = 4):
        self.model_path = Path(model_path)
        self.data_path = Path(data_path)
        self.batch_size = batch_size
        self.num_workers = num_workers

        if device == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        self.model = None
        self.test_loader = None
        self.transform = transforms.Compose([
            transforms.Resize((900, 900)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.results = {}
        self.predictions = {}
        self.features = {}
        self.image_info = {}

        self.timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(f"test_evaluation_{self.timestamp}")
        self.output_dir.mkdir(exist_ok=True)

        self.pred_output_dir = Path("pre_out")
        self.pred_output_dir.mkdir(exist_ok=True)

        print(f"Output directory: {self.output_dir}")
        print(f"Prediction images directory: {self.pred_output_dir}")

    def load_model(self) -> bool:
        try:
            print(f"Loading model from: {self.model_path}")

            if not self.model_path.exists():
                print(f"Error: Model file {self.model_path} does not exist!")
                return False

            self.model = EnhancedContrastiveWormClassifier(
                num_classes=2,
                pretrained=False,
                projection_dim=128,
                temperature=0.5,
                intermediate_dim=16
            ).to(self.device)

            state_dict = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()

            print("Model loaded successfully")
            return True

        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def prepare_test_data(self) -> bool:
        try:
            print(f"Preparing test data from: {self.data_path}")

            test_paths = [
                self.data_path / "Image",
                self.data_path / "day_3" / "Image",
                self.data_path / "Day3" / "Image",
            ]

            test_dir = None
            for path in test_paths:
                if path.exists():
                    test_dir = path
                    break

            if test_dir is None:
                print(f"Error: No test directory found in {self.data_path}")
                return False

            test_dataset = WormDataset(str(test_dir), transform=self.transform)

            if len(test_dataset) == 0:
                print("Error: Test dataset is empty!")
                return False

            self.test_loader = data.DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=0,
                drop_last=False,
                collate_fn=custom_collate_fn
            )

            print(f"Test data prepared: {len(test_dataset)} samples")
            return True

        except Exception as e:
            print(f"Error preparing test data: {e}")
            return False

    def run_evaluation(self) -> Dict:
        print("\n" + "=" * 60)
        print("  COMPREHENSIVE TEST EVALUATION")
        print("=" * 60)

        if self.model is None or self.test_loader is None:
            print("Error: Model or test data not prepared!")
            return {}

        start_time = time.time()

        all_labels = []
        all_preds = []
        all_probs = []
        all_features = []
        all_projections = []
        batch_indices = []
        all_image_infos = []

        print("Running inference on test set...")

        with torch.no_grad():
            for batch_idx, (images, labels, img_infos) in enumerate(tqdm(self.test_loader, desc="Evaluating")):
                images, labels = images.to(self.device), labels.to(self.device)

                logits, features, projections = self.model(
                    images,
                    return_features=True,
                    return_projections=True
                )

                probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
                preds = (probs > 0.5).astype(int)

                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds)
                all_probs.extend(probs)
                all_features.extend(features.cpu().numpy())
                all_projections.extend(projections.cpu().numpy())
                batch_indices.extend([batch_idx] * len(labels))
                all_image_infos.extend(img_infos)

        evaluation_time = time.time() - start_time

        self.predictions = {
            'labels': np.array(all_labels),
            'predictions': np.array(all_preds),
            'probabilities': np.array(all_probs),
            'batch_indices': np.array(batch_indices)
        }

        self.features = {
            'features': np.array(all_features),
            'projections': np.array(all_projections)
        }

        self.image_info = {
            'image_infos': all_image_infos
        }

        metrics = self.compute_metrics()

        self.results = {
            'evaluation_time': evaluation_time,
            'total_samples': len(all_labels),
            'metrics': metrics,
            'model_info': {
                'model_path': str(self.model_path),
                'data_path': str(self.data_path),
                'device': str(self.device),
                'batch_size': self.batch_size
            },
            'class_distribution': {
                'long_lifespan': int(np.sum(np.array(all_labels) == 0)),
                'short_lifespan': int(np.sum(np.array(all_labels) == 1))
            }
        }

        print(f"\nEvaluation completed in {evaluation_time:.2f} seconds")
        return self.results

    def save_prediction_images(self):
        print("Saving prediction images with labels...")

        if not self.image_info or not self.predictions:
            print("Error: No image information or predictions available!")
            return

        class_names = {0: 'Long', 1: 'Short'}

        def get_text_color(true_label, pred_label):
            if true_label == pred_label:
                return (0, 255, 0)
            else:
                return (255, 0, 0)

        try:
            font_large = ImageFont.truetype("arial.ttf", 60)
            font_medium = ImageFont.truetype("arial.ttf", 40)
        except:
            try:
                font_large = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 60)
                font_medium = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", 40)
            except:
                try:
                    font_large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 60)
                    font_medium = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
                except:
                    try:
                        font_large = ImageFont.load_default()
                        font_medium = ImageFont.load_default()
                    except:
                        font_large = None
                        font_medium = None

        for idx in tqdm(range(len(self.predictions['labels'])), desc="Processing images"):
            try:
                true_label = self.predictions['labels'][idx]
                pred_label = self.predictions['predictions'][idx]
                confidence = self.predictions['probabilities'][idx]

                img_info = self.image_info['image_infos'][idx]
                image_path = img_info['path']
                filename = img_info['filename']

                original_img = Image.open(image_path).convert("RGB")

                name_without_ext = os.path.splitext(filename)[0]

                draw = ImageDraw.Draw(original_img)

                img_width, img_height = original_img.size

                true_text = f"True: {class_names[true_label]}"

                text_color = get_text_color(true_label, pred_label)

                margin = 20

                if font_large and font_medium:
                    try:
                        true_bbox = draw.textbbox((0, 0), true_text, font=font_large)

                        true_text_width = true_bbox[2] - true_bbox[0]
                        true_text_height = true_bbox[3] - true_bbox[1]
                    except:
                        true_text_width = len(true_text) * 30
                        true_text_height = 40
                else:
                    true_text_width = len(true_text) * 20
                    true_text_height = 30

                true_bg_coords = [
                    margin - 10, margin - 10,
                    margin + true_text_width + 10, margin + true_text_height + 10
                ]
                draw.rectangle(true_bg_coords, fill=(0, 0, 0))

                if font_large and font_medium:
                    draw.text((margin, margin), true_text, fill=(255, 255, 255), font=font_large)
                else:
                    draw.text((margin, margin), true_text, fill=(255, 255, 255))

                status_text = "✓ CORRECT" if true_label == pred_label else "✗ INCORRECT"
                status_color = (0, 255, 0) if true_label == pred_label else (255, 0, 0)

                status_x = max(img_width - 250, 10)
                status_y = max(img_height - 60, margin + true_text_height + 20)

                status_bg_coords = [
                    status_x - 10, status_y - 10,
                    min(img_width - 10, status_x + 200), min(img_height - 10, status_y + 40)
                ]
                draw.rectangle(status_bg_coords, fill=(0, 0, 0))

                if font_medium:
                    draw.text((status_x, status_y), status_text, fill=status_color, font=font_medium)
                else:
                    draw.text((status_x, status_y), status_text, fill=status_color)

                output_filename = f"{name_without_ext}_result.jpg"
                output_path = self.pred_output_dir / output_filename
                original_img.save(output_path, quality=95)

            except Exception as e:
                print(f"Warning: Failed to process image {idx}: {e}")
                continue

        print(f"Prediction images saved to {self.pred_output_dir}")

        self.create_prediction_summary()

    def create_prediction_summary(self):
        summary_path = self.pred_output_dir / "prediction_summary.txt"

        correct_predictions = np.sum(self.predictions['predictions'] == self.predictions['labels'])
        total_predictions = len(self.predictions['labels'])
        accuracy = correct_predictions / total_predictions

        with open(summary_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("PREDICTION IMAGES SUMMARY\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Total images processed: {total_predictions}\n")
            f.write(f"Correct predictions: {correct_predictions}\n")
            f.write(f"Incorrect predictions: {total_predictions - correct_predictions}\n")
            f.write(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)\n\n")

            f.write("CLASS BREAKDOWN:\n")
            f.write("-" * 30 + "\n")

            long_count = np.sum(self.predictions['labels'] == 0)
            short_count = np.sum(self.predictions['labels'] == 1)
            f.write(f"True Long lifespan: {long_count}\n")
            f.write(f"True Short lifespan: {short_count}\n\n")

            long_mask = self.predictions['labels'] == 0
            short_mask = self.predictions['labels'] == 1

            if long_count > 0:
                long_accuracy = np.sum(self.predictions['predictions'][long_mask] == 0) / long_count
                f.write(f"Long lifespan accuracy: {long_accuracy:.4f} ({long_accuracy * 100:.2f}%)\n")

            if short_count > 0:
                short_accuracy = np.sum(self.predictions['predictions'][short_mask] == 1) / short_count
                f.write(f"Short lifespan accuracy: {short_accuracy:.4f} ({short_accuracy * 100:.2f}%)\n")

            f.write("\n" + "=" * 60 + "\n")
            f.write("IMAGE ANNOTATION LEGEND:\n")
            f.write("- Green text: Correct prediction\n")
            f.write("- Red text: Incorrect prediction\n")
            f.write("- Top-left: True label\n")
            f.write("- Bottom-right: Correctness indicator\n")
            f.write("=" * 60 + "\n")

        print(f"Prediction summary saved to {summary_path}")

    def compute_metrics(self) -> Dict:
        labels = self.predictions['labels']
        preds = self.predictions['predictions']
        probs = self.predictions['probabilities']

        accuracy = accuracy_score(labels, preds)
        precision = precision_score(labels, preds, average='binary', zero_division=0)
        recall = recall_score(labels, preds, average='binary', zero_division=0)
        f1 = f1_score(labels, preds, average='binary', zero_division=0)

        try:
            auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.5
        except ValueError:
            auc = 0.5

        cm = confusion_matrix(labels, preds)

        report = classification_report(labels, preds, target_names=['Long', 'Short'],
                                       output_dict=True, zero_division=0)

        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'auc': float(auc),
            'confusion_matrix': cm.tolist(),
            'classification_report': report,
            'prediction_distribution': {
                'predicted_long': int(np.sum(preds == 0)),
                'predicted_short': int(np.sum(preds == 1))
            },
            'confidence_statistics': {
                'mean_confidence': float(np.mean(probs)),
                'std_confidence': float(np.std(probs)),
                'min_confidence': float(np.min(probs)),
                'max_confidence': float(np.max(probs))
            }
        }

        return metrics

    def analyze_feature_distributions(self) -> Dict:
        print("\nAnalyzing feature distributions...")

        features = self.features['features']
        projections = self.features['projections']
        labels = self.predictions['labels']

        if len(features) == 0:
            print("No features available for analysis")
            return {}

        long_features = features[labels == 0]
        short_features = features[labels == 1]

        feature_stats = {
            'long_lifespan': {
                'mean': float(np.mean(long_features)),
                'std': float(np.std(long_features)),
                'samples': len(long_features)
            },
            'short_lifespan': {
                'mean': float(np.mean(short_features)),
                'std': float(np.std(short_features)),
                'samples': len(short_features)
            },
            'overall': {
                'feature_dim': features.shape[1],
                'projection_dim': projections.shape[1],
                'total_samples': len(features)
            }
        }

        try:
            long_centroid = np.mean(long_features, axis=0)
            short_centroid = np.mean(short_features, axis=0)
            inter_class_distance = float(np.linalg.norm(long_centroid - short_centroid))

            long_variance = float(np.mean(np.var(long_features, axis=0)))
            short_variance = float(np.mean(np.var(short_features, axis=0)))

            feature_stats['separability'] = {
                'inter_class_distance': inter_class_distance,
                'long_intra_variance': long_variance,
                'short_intra_variance': short_variance,
                'separability_ratio': inter_class_distance / (long_variance + short_variance + 1e-8)
            }
        except Exception as e:
            print(f"Warning: Could not compute separability metrics: {e}")
            feature_stats['separability'] = {}

        return feature_stats

    def generate_visualizations(self):
        print("Generating visualizations...")

        plt.rcParams.update({'font.size': 10, 'figure.dpi': 100})

        self._plot_performance_overview()
        self._plot_roc_curve()
        self._plot_confusion_matrix()
        self._plot_prediction_distribution()
        self._plot_feature_space()
        self._plot_per_class_performance()
        self._plot_feature_distributions()

        print(f"Visualizations saved to {self.output_dir}")

    def _plot_performance_overview(self):
        metrics = self.results['metrics']

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
        metric_values = [
            metrics['accuracy'], metrics['precision'],
            metrics['recall'], metrics['f1_score'], metrics['auc']
        ]

        bars = ax1.bar(metric_names, metric_values, color='skyblue', alpha=0.8)
        ax1.set_ylim(0, 1)
        ax1.set_title('Performance Metrics Overview')
        ax1.set_ylabel('Score')

        for bar, value in zip(bars, metric_values):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                     f'{value:.3f}', ha='center', va='bottom')

        class_dist = self.results['class_distribution']
        ax2.pie([class_dist['long_lifespan'], class_dist['short_lifespan']],
                labels=['Long Lifespan', 'Short Lifespan'],
                autopct='%1.1f%%', startangle=90)
        ax2.set_title('Class Distribution in Test Set')

        probs = self.predictions['probabilities']
        ax3.hist(probs, bins=30, alpha=0.7, color='lightgreen')
        ax3.set_xlabel('Prediction Confidence')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Prediction Confidence Distribution')
        ax3.axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='Decision Threshold')
        ax3.legend()

        labels = self.predictions['labels']
        preds = self.predictions['predictions']

        jitter = 0.1
        x_jitter = labels + np.random.normal(0, jitter, len(labels))
        y_jitter = preds + np.random.normal(0, jitter, len(preds))

        ax4.scatter(x_jitter, y_jitter, alpha=0.6, color='orange')
        ax4.set_xlabel('True Labels')
        ax4.set_ylabel('Predictions')
        ax4.set_title('Predictions vs True Labels')
        ax4.set_xticks([0, 1])
        ax4.set_yticks([0, 1])
        ax4.set_xticklabels(['Long', 'Short'])
        ax4.set_yticklabels(['Long', 'Short'])

        plt.tight_layout()
        plt.savefig(self.output_dir / 'performance_overview.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_roc_curve(self):
        labels = self.predictions['labels']
        probs = self.predictions['probabilities']

        try:
            fpr, tpr, thresholds = roc_curve(labels, probs)
            auc_score = self.results['metrics']['auc']

            plt.figure(figsize=(10, 8))
            plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc_score:.4f})')
            plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')

            optimal_idx = np.argmax(tpr - fpr)
            optimal_threshold = thresholds[optimal_idx]
            plt.plot(fpr[optimal_idx], tpr[optimal_idx], 'ro', markersize=8,
                     label=f'Optimal Threshold = {optimal_threshold:.3f}')

            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend()
            plt.grid(True, alpha=0.3)

            plt.savefig(self.output_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
            plt.close()

        except Exception as e:
            print(f"Warning: Could not generate ROC curve: {e}")

    def _plot_confusion_matrix(self):
        cm = np.array(self.results['metrics']['confusion_matrix'])

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Long', 'Short'],
                    yticklabels=['Long', 'Short'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')

        plt.savefig(self.output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_prediction_distribution(self):
        labels = self.predictions['labels']
        probs = self.predictions['probabilities']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        long_probs = probs[labels == 0]
        short_probs = probs[labels == 1]

        ax1.hist(long_probs, bins=20, alpha=0.7, label='Long Lifespan (True)', color='blue')
        ax1.hist(short_probs, bins=20, alpha=0.7, label='Short Lifespan (True)', color='red')
        ax1.axvline(x=0.5, color='black', linestyle='--', alpha=0.7, label='Decision Threshold')
        ax1.set_xlabel('Prediction Confidence (P(Short))')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Prediction Confidence by True Class')
        ax1.legend()

        correct = (self.predictions['predictions'] == labels)
        correct_probs = probs[correct]
        incorrect_probs = probs[~correct]

        ax2.hist(correct_probs, bins=20, alpha=0.7, label='Correct Predictions', color='green')
        ax2.hist(incorrect_probs, bins=20, alpha=0.7, label='Incorrect Predictions', color='red')
        ax2.axvline(x=0.5, color='black', linestyle='--', alpha=0.7, label='Decision Threshold')
        ax2.set_xlabel('Prediction Confidence')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Prediction Confidence by Correctness')
        ax2.legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / 'prediction_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_feature_space(self):
        if len(self.features['features']) < 10:
            print("Not enough samples for feature space analysis")
            return

        features = self.features['features']
        projections = self.features['projections']
        labels = self.predictions['labels']

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        n_samples = min(1000, len(features))
        indices = np.random.choice(len(features), n_samples, replace=False)

        features_sub = features[indices]
        projections_sub = projections[indices]
        labels_sub = labels[indices]

        try:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, n_samples // 4))
            features_tsne = tsne.fit_transform(features_sub)

            scatter1 = ax1.scatter(features_tsne[:, 0], features_tsne[:, 1],
                                   c=labels_sub, cmap='viridis', alpha=0.7)
            ax1.set_title('Feature Space - t-SNE')
            ax1.set_xlabel('t-SNE 1')
            ax1.set_ylabel('t-SNE 2')
            plt.colorbar(scatter1, ax=ax1, label='True Label')

        except Exception as e:
            ax1.text(0.5, 0.5, f't-SNE failed: {e}', ha='center', va='center', transform=ax1.transAxes)

        long_features = features[labels == 0]
        short_features = features[labels == 1]

        long_means = np.mean(long_features, axis=1)
        short_means = np.mean(short_features, axis=1)

        ax2.hist(long_means, bins=30, alpha=0.7, label='Long Lifespan', color='blue')
        ax2.hist(short_means, bins=30, alpha=0.7, label='Short Lifespan', color='red')
        ax2.set_xlabel('Mean Feature Value')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Feature Mean Distribution by Class')
        ax2.legend()

        if projections_sub.shape[1] >= 2:
            scatter3 = ax3.scatter(projections_sub[:, 0], projections_sub[:, 1],
                                   c=labels_sub, cmap='viridis', alpha=0.7)
            ax3.set_title('Contrastive Projection Space')
            ax3.set_xlabel('Projection Dim 1')
            ax3.set_ylabel('Projection Dim 2')
            plt.colorbar(scatter3, ax=ax3, label='True Label')
        else:
            ax3.text(0.5, 0.5, 'Projection dim < 2', ha='center', va='center', transform=ax3.transAxes)

        feature_vars = np.var(features, axis=0)
        ax4.plot(feature_vars[:min(200, len(feature_vars))], alpha=0.7)
        ax4.set_xlabel('Feature Index')
        ax4.set_ylabel('Variance')
        ax4.set_title('Feature Variance Distribution (First 200 features)')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_space_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_per_class_performance(self):
        report = self.results['metrics']['classification_report']

        classes = ['Long', 'Short']
        precision_scores = [report['Long']['precision'], report['Short']['precision']]
        recall_scores = [report['Long']['recall'], report['Short']['recall']]
        f1_scores = [report['Long']['f1-score'], report['Short']['f1-score']]
        support = [report['Long']['support'], report['Short']['support']]

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

        x = np.arange(len(classes))
        width = 0.25

        ax1.bar(x - width, precision_scores, width, label='Precision', alpha=0.8)
        ax1.bar(x, recall_scores, width, label='Recall', alpha=0.8)
        ax1.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)

        ax1.set_xlabel('Class')
        ax1.set_ylabel('Score')
        ax1.set_title('Per-Class Performance Metrics')
        ax1.set_xticks(x)
        ax1.set_xticklabels(classes)
        ax1.legend()
        ax1.set_ylim(0, 1)

        ax2.bar(classes, support, color=['blue', 'red'], alpha=0.7)
        ax2.set_xlabel('Class')
        ax2.set_ylabel('Number of Samples')
        ax2.set_title('Class Support in Test Set')

        labels = self.predictions['labels']
        probs = self.predictions['probabilities']

        long_probs = probs[labels == 0]
        short_probs = probs[labels == 1]

        ax3.boxplot([long_probs, short_probs], labels=classes)
        ax3.set_ylabel('Prediction Confidence')
        ax3.set_title('Prediction Confidence by True Class')
        ax3.grid(True, alpha=0.3)

        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        bin_accuracies = []

        for i in range(n_bins):
            mask = (probs >= bin_edges[i]) & (probs < bin_edges[i + 1])
            if mask.sum() > 0:
                bin_acc = (self.predictions['predictions'][mask] == labels[mask]).mean()
                bin_accuracies.append(bin_acc)
            else:
                bin_accuracies.append(0)

        ax4.plot(bin_centers, bin_accuracies, 'o-', linewidth=2, markersize=6)
        ax4.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Random')
        ax4.set_xlabel('Prediction Confidence Bin')
        ax4.set_ylabel('Accuracy')
        ax4.set_title('Accuracy vs Confidence Level')
        ax4.grid(True, alpha=0.3)
        ax4.legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / 'per_class_performance.png', dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_feature_distributions(self):
        feature_stats = self.analyze_feature_distributions()

        if not feature_stats:
            print("No feature statistics available for visualization")
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        stats_names = ['Mean', 'Std', 'Samples']
        long_stats = [
            feature_stats['long_lifespan']['mean'],
            feature_stats['long_lifespan']['std'],
            feature_stats['long_lifespan']['samples'] / 100
        ]
        short_stats = [
            feature_stats['short_lifespan']['mean'],
            feature_stats['short_lifespan']['std'],
            feature_stats['short_lifespan']['samples'] / 100
        ]

        x = np.arange(len(stats_names))
        width = 0.35

        ax1.bar(x - width / 2, long_stats, width, label='Long Lifespan', alpha=0.7, color='blue')
        ax1.bar(x + width / 2, short_stats, width, label='Short Lifespan', alpha=0.7, color='red')
        ax1.set_xlabel('Statistics')
        ax1.set_ylabel('Value')
        ax1.set_title('Feature Statistics by Class')
        ax1.set_xticks(x)
        ax1.set_xticklabels(stats_names)
        ax1.legend()

        overall_info = feature_stats['overall']
        dims = ['Feature Dim', 'Projection Dim', 'Total Samples']
        values = [
            overall_info['feature_dim'],
            overall_info['projection_dim'],
            overall_info['total_samples']
        ]

        ax2.bar(dims, values, color=['skyblue', 'lightgreen', 'orange'], alpha=0.7)
        ax2.set_ylabel('Count')
        ax2.set_title('Model Architecture Information')
        for i, v in enumerate(values):
            ax2.text(i, v + max(values) * 0.01, str(v), ha='center', va='bottom')

        if 'separability' in feature_stats and feature_stats['separability']:
            sep_stats = feature_stats['separability']
            sep_names = ['Inter-class\nDistance', 'Long Intra\nVariance', 'Short Intra\nVariance',
                         'Separability\nRatio']
            sep_values = [
                sep_stats.get('inter_class_distance', 0),
                sep_stats.get('long_intra_variance', 0),
                sep_stats.get('short_intra_variance', 0),
                sep_stats.get('separability_ratio', 0)
            ]

            bars = ax3.bar(sep_names, sep_values, color=['purple', 'blue', 'red', 'green'], alpha=0.7)
            ax3.set_ylabel('Value')
            ax3.set_title('Feature Space Separability Analysis')

            for bar, value in zip(bars, sep_values):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width() / 2., height + max(sep_values) * 0.01,
                         f'{value:.3f}', ha='center', va='bottom')
        else:
            ax3.text(0.5, 0.5, 'Separability analysis\nnot available',
                     ha='center', va='center', transform=ax3.transAxes)

        features = self.features['features']
        labels = self.predictions['labels']

        long_features = features[labels == 0]
        short_features = features[labels == 1]

        long_norms = np.linalg.norm(long_features, axis=1)
        short_norms = np.linalg.norm(short_features, axis=1)

        ax4.hist(long_norms, bins=30, alpha=0.7, label='Long Lifespan', color='blue')
        ax4.hist(short_norms, bins=30, alpha=0.7, label='Short Lifespan', color='red')
        ax4.set_xlabel('Feature Vector Norm')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Feature Vector Norm Distribution by Class')
        ax4.legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()

    def save_results(self):
        print("Saving evaluation results...")

        results_file = self.output_dir / 'evaluation_results.json'
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=4, default=str)

        predictions_df = pd.DataFrame({
            'true_label': self.predictions['labels'],
            'predicted_label': self.predictions['predictions'],
            'prediction_probability': self.predictions['probabilities'],
            'batch_index': self.predictions['batch_indices'],
            'image_path': [info['path'] for info in self.image_info['image_infos']]
        })
        predictions_df.to_csv(self.output_dir / 'predictions.csv', index=False)

        feature_stats = self.analyze_feature_distributions()
        if feature_stats:
            feature_file = self.output_dir / 'feature_analysis.json'
            with open(feature_file, 'w') as f:
                json.dump(feature_stats, f, indent=4, default=str)

        self.generate_text_report()

        print(f"Results saved to {self.output_dir}")

    def generate_text_report(self):
        report_file = self.output_dir / 'evaluation_report.txt'

        with open(report_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("  C. elegans LIFESPAN CLASSIFICATION - TEST EVALUATION REPORT\n")
            f.write("=" * 80 + "\n\n")

            f.write("MODEL INFORMATION:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Model Path: {self.results['model_info']['model_path']}\n")
            f.write(f"Data Path: {self.results['model_info']['data_path']}\n")
            f.write(f"Device: {self.results['model_info']['device']}\n")
            f.write(f"Batch Size: {self.results['model_info']['batch_size']}\n")
            f.write(f"Evaluation Time: {self.results['evaluation_time']:.2f} seconds\n\n")

            f.write("DATASET INFORMATION:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Total Samples: {self.results['total_samples']}\n")
            f.write(f"Long Lifespan Samples: {self.results['class_distribution']['long_lifespan']}\n")
            f.write(f"Short Lifespan Samples: {self.results['class_distribution']['short_lifespan']}\n")
            f.write(
                f"Class Balance: {self.results['class_distribution']['long_lifespan'] / self.results['total_samples']:.3f} / {self.results['class_distribution']['short_lifespan'] / self.results['total_samples']:.3f}\n\n")

            f.write("PERFORMANCE METRICS:\n")
            f.write("-" * 40 + "\n")
            metrics = self.results['metrics']
            f.write(f"Accuracy:  {metrics['accuracy']:.4f}\n")
            f.write(f"Precision: {metrics['precision']:.4f}\n")
            f.write(f"Recall:    {metrics['recall']:.4f}\n")
            f.write(f"F1-Score:  {metrics['f1_score']:.4f}\n")
            f.write(f"AUC:       {metrics['auc']:.4f}\n\n")

            f.write("CONFUSION MATRIX:\n")
            f.write("-" * 40 + "\n")
            cm = np.array(metrics['confusion_matrix'])
            f.write("           Predicted\n")
            f.write("           Long  Short\n")
            f.write(f"True Long  {cm[0, 0]:4d}  {cm[0, 1]:4d}\n")
            f.write(f"    Short  {cm[1, 0]:4d}  {cm[1, 1]:4d}\n\n")

            f.write("PER-CLASS METRICS:\n")
            f.write("-" * 40 + "\n")
            report = metrics['classification_report']
            f.write(f"Long Lifespan:\n")
            f.write(f"  Precision: {report['Long']['precision']:.4f}\n")
            f.write(f"  Recall:    {report['Long']['recall']:.4f}\n")
            f.write(f"  F1-Score:  {report['Long']['f1-score']:.4f}\n")
            f.write(f"  Support:   {report['Long']['support']}\n\n")

            f.write(f"Short Lifespan:\n")
            f.write(f"  Precision: {report['Short']['precision']:.4f}\n")
            f.write(f"  Recall:    {report['Short']['recall']:.4f}\n")
            f.write(f"  F1-Score:  {report['Short']['f1-score']:.4f}\n")
            f.write(f"  Support:   {report['Short']['support']}\n\n")

            f.write("PREDICTION CONFIDENCE STATISTICS:\n")
            f.write("-" * 40 + "\n")
            conf_stats = metrics['confidence_statistics']
            f.write(f"Mean Confidence: {conf_stats['mean_confidence']:.4f}\n")
            f.write(f"Std Confidence:  {conf_stats['std_confidence']:.4f}\n")
            f.write(f"Min Confidence:  {conf_stats['min_confidence']:.4f}\n")
            f.write(f"Max Confidence:  {conf_stats['max_confidence']:.4f}\n\n")

            feature_stats = self.analyze_feature_distributions()
            if feature_stats:
                f.write("FEATURE SPACE ANALYSIS:\n")
                f.write("-" * 40 + "\n")
                f.write("Feature Statistics:\n")
                f.write(f"  Feature Dimension: {feature_stats['overall']['feature_dim']}\n")
                f.write(f"  Projection Dimension: {feature_stats['overall']['projection_dim']}\n")
                f.write(f"  Total Samples: {feature_stats['overall']['total_samples']}\n\n")

                f.write("Class-wise Feature Statistics:\n")
                f.write(
                    f"  Long Lifespan - Mean: {feature_stats['long_lifespan']['mean']:.4f}, Std: {feature_stats['long_lifespan']['std']:.4f}\n")
                f.write(
                    f"  Short Lifespan - Mean: {feature_stats['short_lifespan']['mean']:.4f}, Std: {feature_stats['short_lifespan']['std']:.4f}\n")

                if 'separability' in feature_stats and feature_stats['separability']:
                    sep = feature_stats['separability']
                    f.write(f"  Inter-class Distance: {sep.get('inter_class_distance', 0):.4f}\n")
                    f.write(f"  Separability Ratio: {sep.get('separability_ratio', 0):.4f}\n")
                f.write("\n")

            f.write("PREDICTION IMAGES:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Annotated images saved to: {self.pred_output_dir}\n")
            f.write("Each image shows:\n")
            f.write("  - True label\n")
            f.write("  - Color coding: Green for correct, Red for incorrect predictions\n")
            f.write("  - Correctness indicator in bottom-right corner\n\n")

            f.write("EVALUATION SUMMARY:\n")
            f.write("-" * 40 + "\n")
            f.write(f"The model achieved an accuracy of {metrics['accuracy']:.1%} ")
            f.write(f"and an AUC of {metrics['auc']:.4f} on the test set.\n")

            if metrics['auc'] >= 0.9:
                f.write("This represents excellent performance.\n")
            elif metrics['auc'] >= 0.8:
                f.write("This represents good performance.\n")
            elif metrics['auc'] >= 0.7:
                f.write("This represents fair performance.\n")
            else:
                f.write("This indicates potential issues with the model.\n")

            f.write(f"\nEvaluation completed on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n")

    def run_complete_evaluation(self) -> bool:
        print("Starting complete test evaluation pipeline...")

        if not self.load_model():
            print("Failed to load model!")
            return False

        if not self.prepare_test_data():
            print("Failed to prepare test data!")
            return False

        results = self.run_evaluation()
        if not results:
            print("Evaluation failed!")
            return False

        try:
            self.save_prediction_images()
        except Exception as e:
            print(f"Warning: Prediction image saving failed: {e}")

        try:
            self.generate_visualizations()
        except Exception as e:
            print(f"Warning: Visualization generation failed: {e}")

        try:
            self.save_results()
        except Exception as e:
            print(f"Warning: Results saving failed: {e}")

        self.print_summary()

        return True

    def print_summary(self):
        print("\n" + "=" * 80)
        print("  EVALUATION COMPLETED SUCCESSFULLY!")
        print("=" * 80)

        metrics = self.results['metrics']
        print(f"PERFORMANCE SUMMARY:")
        print(f"   Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.1f}%)")
        print(f"   AUC:       {metrics['auc']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall:    {metrics['recall']:.4f}")
        print(f"   F1-Score:  {metrics['f1_score']:.4f}")

        print(f"\nDATASET INFO:")
        print(f"   Total samples: {self.results['total_samples']}")
        print(f"   Long lifespan: {self.results['class_distribution']['long_lifespan']}")
        print(f"   Short lifespan: {self.results['class_distribution']['short_lifespan']}")

        print(f"\nTIMING:")
        print(f"   Evaluation time: {self.results['evaluation_time']:.2f} seconds")
        print(f"   Time per sample: {self.results['evaluation_time'] / self.results['total_samples'] * 1000:.2f} ms")

        feature_stats = self.analyze_feature_distributions()
        if feature_stats:
            print(f"\nFEATURE SPACE:")
            print(f"   Feature dimension: {feature_stats['overall']['feature_dim']}")
            print(f"   Projection dimension: {feature_stats['overall']['projection_dim']}")
            if 'separability' in feature_stats and feature_stats['separability']:
                sep_ratio = feature_stats['separability'].get('separability_ratio', 0)
                print(f"   Class separability ratio: {sep_ratio:.4f}")

        print(f"\nOUTPUT FILES:")
        print(f"   Results: {self.output_dir}/evaluation_results.json")
        print(f"   Predictions: {self.output_dir}/predictions.csv")
        print(f"   Report: {self.output_dir}/evaluation_report.txt")
        print(f"   Visualizations: {self.output_dir}/*.png")
        print(f"   Prediction Images: {self.pred_output_dir}/*_result.jpg")
        print(f"   Prediction Summary: {self.pred_output_dir}/prediction_summary.txt")

        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description='C. elegans Lifespan Classification - Test Evaluation')

    parser.add_argument('--model_path', type=str, required=False, default='best_model_auc_20250701_153029.pth',
                        help='Path to the trained model file (.pth)')
    parser.add_argument('--data_path', type=str, required=False, default='./',
                        help='Path to the test data directory')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='Computing device (default: auto)')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for evaluation (default: 16)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers (default: 4)')

    args = parser.parse_args()

    model_path = Path(args.model_path)
    data_path = Path(args.data_path)

    if not model_path.exists():
        print(f"Error: Model file {model_path} does not exist!")
        return False

    if not data_path.exists():
        print(f"Error: Data directory {data_path} does not exist!")
        return False

    print(f"C. elegans Lifespan Classification - Test Evaluation")
    print(f"Model: {model_path}")
    print(f"Data: {data_path}")
    print(f"Device: {args.device}")

    evaluator = ModelTestEvaluator(
        model_path=str(model_path),
        data_path=str(data_path),
        device=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    success = evaluator.run_complete_evaluation()

    if success:
        print(f"\nEvaluation completed successfully!")
        print(f"Results saved to: {evaluator.output_dir}")
        print(f"Prediction images saved to: {evaluator.pred_output_dir}")
        return True
    else:
        print(f"\nEvaluation failed!")
        return False


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    success = main()
    exit(0 if success else 1)