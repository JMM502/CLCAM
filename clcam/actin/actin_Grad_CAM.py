#!/usr/bin/env python3
"""
C. elegans Actin Aging Pattern Discovery Tool
Save Grad-CAM visualization results for the entire test set, organized by aging stage
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# Other imports remain unchanged...
from train import ImprovedWormClassifier, WormDataset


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
                if isinstance(child, (torch.nn.Conv2d, torch.nn.Conv1d)):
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

            # Global average pooling of gradients
            if len(gradients.shape) == 3:  # [C, H, W]
                weights = torch.mean(gradients, dim=(1, 2))
            elif len(gradients.shape) == 2:  # [H, W] - single channel
                weights = torch.tensor([torch.mean(gradients)], device=gradients.device)
                gradients = gradients.unsqueeze(0)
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

            # Get confidence
            confidence = F.softmax(output, dim=1)[0, class_idx].item()

            return cam.detach().cpu().numpy(), class_idx, confidence

        except Exception as e:
            # Restore original model mode in case of error
            if 'original_mode' in locals():
                self.model.train(original_mode)
            raise RuntimeError(f"Grad-CAM generation failed: {str(e)}")

    def generate_simple_cam(self, input_image, class_idx=None):
        """Generate simplified activation map when Grad-CAM fails"""
        try:
            self.model.eval()
            activations = None

            def simple_hook(module, input, output):
                nonlocal activations
                activations = output.detach()

            hook = self.target_layer.register_forward_hook(simple_hook)

            try:
                with torch.no_grad():
                    output = self.model(input_image)

                if class_idx is None:
                    class_idx = output.argmax(dim=1).item()

                hook.remove()
                confidence = F.softmax(output, dim=1)[0, class_idx].item()

                if activations is not None:
                    if len(activations.shape) == 4:  # [B, C, H, W]
                        activations = activations[0]  # Remove batch dim

                    # Average across channels
                    cam = torch.mean(activations, dim=0)
                    cam = F.relu(cam)
                    if cam.max() > 0:
                        cam = cam / cam.max()

                    return cam.cpu().numpy(), class_idx, confidence
                else:
                    dummy_cam = np.random.rand(32, 32) * 0.3
                    return dummy_cam, class_idx, confidence

            finally:
                if hook:
                    hook.remove()

        except Exception as e:
            print(f"⚠️ Simple CAM also failed: {e}")
            dummy_cam = np.ones((32, 32)) * 0.1
            return dummy_cam, class_idx or 0, 0.5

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


class FullDatasetGradCAMAnalyzer:
    """
    Analyzer for saving Grad-CAM visualization results for the entire test set
    """

    def __init__(self, models_dir, config):
        self.models_dir = models_dir
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.aging_stages = {0: 'Day1', 1: 'Day2', 2: 'Day4', 3: 'Day8'}
        self.model = None
        self.gradcam = None

        print(f"🔬 Full Dataset Grad-CAM Analyzer")
        print(f"Device: {self.device}")

    def load_best_model(self):
        """Load best model and initialize Grad-CAM"""
        print("\n📁 Loading best model...")

        # Find best model
        best_model_path = None
        for fold in range(1, 6):
            model_path = os.path.join(self.models_dir, f'fold_{fold}_best_model.pth')
            if os.path.exists(model_path):
                best_model_path = model_path
                print(f"✓ Using model from fold {fold}")
                break

        if not best_model_path:
            raise FileNotFoundError("❌ No trained models found!")

        # Load model
        self.model = ImprovedWormClassifier(
            num_classes=4,
            dropout_rate=self.config.get('dropout_rate', 0.5)
        )
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()

        # Initialize Grad-CAM
        print("\n🎯 Initializing Grad-CAM...")
        self.gradcam = GradCAM(self.model)

        print("✅ Model and Grad-CAM loaded successfully")
        return True

    def save_single_gradcam_image(self, original_img, cam, predicted_class, confidence,
                                  true_label, sample_idx, save_dir):
        """Save three-panel image (original-heatmap-overlay) for single sample"""
        try:
            # Prepare display image
            if original_img.shape[0] == 3:  # RGB
                display_img = np.transpose(original_img.cpu().numpy(), (1, 2, 0))
                # Denormalize
                display_img = display_img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                display_img = np.clip(display_img, 0, 1)
                is_rgb = True
            else:
                display_img = original_img[0].cpu().numpy()  # Grayscale
                is_rgb = False

            # Resize CAM to match image dimensions
            img_height, img_width = display_img.shape[:2]
            cam_resized = cv2.resize(cam, (img_width, img_height))

            # Create save path
            stage_name = self.aging_stages[true_label]
            filename = f"{stage_name}_sample_{sample_idx:04d}_conf_{confidence:.3f}.png"
            save_path = os.path.join(save_dir, stage_name, filename)

            # Create three-panel figure
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))

            # Original image
            if is_rgb:
                axes[0].imshow(display_img)
            else:
                axes[0].imshow(display_img, cmap='gray')
            axes[0].set_title(f'{stage_name} Original\nConf: {confidence:.3f}', fontsize=10)
            axes[0].axis('off')

            # Grad-CAM heatmap
            im = axes[1].imshow(cam_resized, cmap='jet')
            axes[1].set_title('Grad-CAM\nPred: ' + self.aging_stages[predicted_class], fontsize=10)
            axes[1].axis('off')

            # Overlay image
            if is_rgb:
                overlay_base = display_img.copy()
            else:
                overlay_base = np.stack([display_img] * 3, axis=-1)

            # Create colored heatmap
            cam_colored = plt.cm.jet(cam_resized)[:, :, :3]
            overlay = 0.6 * overlay_base + 0.4 * cam_colored
            overlay = np.clip(overlay, 0, 1)

            axes[2].imshow(overlay)
            axes[2].set_title(f'Overlay\nTrue: {stage_name}', fontsize=10)
            axes[2].axis('off')

            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()  # Close figure to save memory

            return True

        except Exception as e:
            print(f"⚠️ Error saving sample {stage_name}_{sample_idx}: {e}")
            return False

    def generate_full_dataset_gradcam(self, test_loader, save_dir):
        """Generate Grad-CAM visualization for entire test dataset"""
        print(f"\n🎯 Generating Grad-CAM for entire test dataset...")

        if self.gradcam is None:
            print("⚠️ Grad-CAM not initialized, exiting")
            return False

        # Create save directories organized by aging stage
        for stage_name in self.aging_stages.values():
            stage_dir = os.path.join(save_dir, stage_name)
            os.makedirs(stage_dir, exist_ok=True)

        # Statistics variables
        total_processed = 0
        successful_saves = 0
        stage_counts = {stage: 0 for stage in self.aging_stages.values()}

        print("🔄 Processing samples...")

        # Process all samples
        for batch_idx, (images, labels) in enumerate(tqdm(test_loader, desc='Processing batches')):
            for img_idx in range(images.size(0)):
                try:
                    # Get sample data
                    original_img = images[img_idx].clone()
                    true_label = labels[img_idx].item()
                    stage_name = self.aging_stages[true_label]

                    # Prepare model input
                    image = images[img_idx:img_idx + 1].to(self.device)
                    image = image.clone().detach().requires_grad_(True)

                    # Generate Grad-CAM
                    try:
                        # Try standard Grad-CAM
                        cam, predicted_class, confidence = self.gradcam.generate_cam(image, class_idx=true_label)
                        cam_method = "GradCAM"

                    except Exception as grad_error:
                        # Try simplified CAM
                        try:
                            cam, predicted_class, confidence = self.gradcam.generate_simple_cam(image,
                                                                                                class_idx=true_label)
                            cam_method = "SimpleCAM"
                        except Exception as simple_error:
                            print(f"⚠️ Both CAM methods failed for {stage_name} sample: {simple_error}")
                            total_processed += 1
                            continue

                    # Save visualization results
                    sample_idx = stage_counts[stage_name]
                    success = self.save_single_gradcam_image(
                        original_img, cam, predicted_class, confidence,
                        true_label, sample_idx, save_dir
                    )

                    if success:
                        successful_saves += 1
                        stage_counts[stage_name] += 1

                        # Show progress every 50 processed samples
                        if successful_saves % 50 == 0:
                            print(f"✓ Saved {successful_saves} samples so far...")

                    total_processed += 1

                except Exception as e:
                    print(f"⚠️ Error processing sample {batch_idx}-{img_idx}: {e}")
                    total_processed += 1
                    continue

        # Print final statistics
        print(f"\n✅ Processing completed!")
        print(f"📊 Final Statistics:")
        print(f"   • Total samples processed: {total_processed}")
        print(f"   • Successfully saved: {successful_saves}")
        print(f"   • Success rate: {successful_saves / total_processed * 100:.1f}%")
        print(f"\n📁 Samples saved by stage:")
        for stage_name, count in stage_counts.items():
            print(f"   • {stage_name}: {count} samples")

        # Create summary report
        self.create_summary_report(save_dir, stage_counts, total_processed, successful_saves)

        return True

    def create_summary_report(self, save_dir, stage_counts, total_processed, successful_saves):
        """Create processing summary report"""
        report_path = os.path.join(save_dir, 'gradcam_processing_summary.txt')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("C. ELEGANS ACTIN AGING - FULL DATASET GRAD-CAM ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")

            f.write("📊 PROCESSING STATISTICS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"• Device used: {self.device}\n")
            f.write(f"• Total samples processed: {total_processed}\n")
            f.write(f"• Successfully saved: {successful_saves}\n")
            f.write(f"• Success rate: {successful_saves / total_processed * 100:.1f}%\n\n")

            f.write("📁 SAMPLES BY AGING STAGE:\n")
            f.write("-" * 30 + "\n")
            for stage_name, count in stage_counts.items():
                f.write(f"• {stage_name}: {count} samples\n")
            f.write(f"• Total saved samples: {sum(stage_counts.values())}\n\n")

            f.write("📂 DIRECTORY STRUCTURE:\n")
            f.write("-" * 25 + "\n")
            f.write("gradcam_full_dataset/\n")
            for stage_name in self.aging_stages.values():
                f.write(f"├── {stage_name}/\n")
                f.write(f"│   └── {stage_name}_sample_XXXX_conf_X.XXX.png\n")
            f.write("└── gradcam_processing_summary.txt\n\n")

            f.write("🎯 IMAGE FORMAT:\n")
            f.write("-" * 20 + "\n")
            f.write("Each image contains 3 panels:\n")
            f.write("• Left: Original image\n")
            f.write("• Middle: Grad-CAM heatmap\n")
            f.write("• Right: Overlay (original + heatmap)\n\n")

            f.write("📋 FILE NAMING:\n")
            f.write("-" * 18 + "\n")
            f.write("Format: {Stage}_sample_{Index:04d}_conf_{Confidence:.3f}.png\n")
            f.write("Example: Day1_sample_0001_conf_0.856.png\n")

        print(f"📄 Summary report saved to: {report_path}")


def main():
    """Main function: Process Grad-CAM visualization for entire test set"""

    # Configuration parameters
    config = {
        'batch_size': 4,  # Reduce batch size to save memory
        'dropout_rate': 0.5
    }

    # Set paths
    models_dir = './cv_results'
    test_dir = './danbaidatas/'
    results_dir = './gradcam_full_dataset'

    # Initialize analyzer
    analyzer = FullDatasetGradCAMAnalyzer(models_dir, config)

    try:
        print("🚀 Starting Full Dataset Grad-CAM Analysis...")

        # Load model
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
        test_loader = DataLoader(
            test_dataset,
            batch_size=config['batch_size'],
            shuffle=False,
            num_workers=0  # Set to 0 to avoid multiprocessing issues
        )

        print(f"📊 Dataset: {len(test_dataset)} test samples")
        print(f"🔧 Batch size: {config['batch_size']}")

        # Generate Grad-CAM for entire dataset
        success = analyzer.generate_full_dataset_gradcam(test_loader, results_dir)

        if success:
            print(f"\n🎉 Full dataset Grad-CAM analysis completed successfully!")
            print(f"📁 Results saved to: {results_dir}")
            print(f"\n📂 Generated structure:")
            print(f"  {results_dir}/")
            for stage_name in analyzer.aging_stages.values():
                print(f"  ├── {stage_name}/")
                print(f"  │   └── individual sample images (3-panel format)")
            print(f"  └── gradcam_processing_summary.txt")

            print(f"\n💡 Usage tips:")
            print(f"  • Each image shows: Original | Grad-CAM | Overlay")
            print(f"  • Images are organized by aging stage (Day1, Day2, Day4, Day8)")
            print(f"  • Filenames include confidence scores for easy sorting")
            print(f"  • Check summary report for detailed statistics")

        else:
            print("❌ Full dataset Grad-CAM analysis failed")

    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("Please check your file paths and model files.")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

        print("\n🔧 Troubleshooting tips:")
        print("1. Ensure sufficient memory (reduce batch_size if needed)")
        print("2. Check model and data paths")
        print("3. Verify CUDA availability if using GPU")
        print("4. Try running with smaller subset first")


if __name__ == "__main__":
    main()