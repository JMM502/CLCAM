import os
import torch
import torch.utils.data as data
from torchvision import transforms
from PIL import Image
from torchvision.transforms import (
    RandomHorizontalFlip, RandomRotation, ColorJitter, RandomErasing,
    RandomGrayscale, RandomPerspective
)
from collections import Counter


class WormDataset(data.Dataset):
    """
    Dataset class for C. elegans lifespan classification.

    This dataset loads straightened worm images from organized directories
    and provides labels for long-lived vs short-lived classification.
    """

    def __init__(self, root_dir, transform=None):
        """
        Initialize the dataset.

        Args:
            root_dir (str): Root directory of the dataset.
            transform (transforms.Compose): Image transformations.
        """
        self.root_dir = root_dir
        self.classes = ["long", "short"]
        self.samples = []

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
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        """
        Get a data sample by index.

        Args:
            index (int): Data index.

        Returns:
            tuple: (image, label)
        """
        o_path, cls = self.samples[index]
        o_img = Image.open(o_path).convert("RGB")

        if self.transform:
            o_img = self.transform(o_img)

        label = self.class_to_idx[cls]
        return o_img, label


# Data Transforms
transform_train = transforms.Compose([
    transforms.Resize((900, 900)),
    RandomHorizontalFlip(p=0.5),
    RandomRotation(15),
    ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    RandomGrayscale(p=0.1),
    RandomPerspective(distortion_scale=0.2, p=0.3),
    transforms.ToTensor(),
    RandomErasing(p=0.3),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

transform_valtest = transforms.Compose([
    transforms.Resize((900, 900)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def compute_class_weights(dataset):
    """Compute class weights using inverse frequency."""
    if len(dataset.samples) == 0:
        print("Warning: Empty dataset, using default weights [1.0, 1.0]")
        return torch.tensor([1.0, 1.0], dtype=torch.float)

    labels = [dataset.class_to_idx[sample[1]] for sample in dataset.samples]
    counter = Counter(labels)
    total = sum(counter.values())
    class_weights = []
    for cls in sorted(counter.keys()):
        class_weights.append(total / (len(counter) * counter[cls]))
    return torch.tensor(class_weights, dtype=torch.float)


def prepare_data_loaders(base_path, batch_size=8, num_workers=4):
    """Prepare data loaders with enhanced error handling."""
    print(f"Dataset base path: {base_path}")

    # Day 3 data path
    day_path = os.path.join(base_path, "day3")

    if not os.path.exists(day_path):
        print(f"Warning: Day 3 directory {day_path} does not exist!")
        alternatives = ["day_3", "Day3", "Day_3", "d3", "3", "day1", "Day1", "Day_1", "d1", "1"]
        found = False
        for alt in alternatives:
            alt_path = os.path.join(base_path, alt)
            if os.path.exists(alt_path):
                day_path = alt_path
                print(f"Found alternative date directory: {day_path}")
                found = True
                break

        if not found:
            print("Error: No valid date directory found!")
            return None, None, None, torch.tensor([1.0, 1.0])

    # Training, validation and test paths
    train_path = os.path.join(day_path, "train")
    valid_path = os.path.join(day_path, "valid")
    test_path = os.path.join(day_path, "test")

    # Check paths and find alternatives if needed
    for path_name, path_var in [("train", train_path), ("valid", valid_path), ("test", test_path)]:
        if not os.path.exists(path_var):
            alternatives = {
                "train": ["training", "train_set", "tr"],
                "valid": ["validation", "val", "dev", "val_set"],
                "test": ["testing", "test_set", "te"]
            }
            for alt in alternatives[path_name]:
                alt_path = os.path.join(day_path, alt)
                if os.path.exists(alt_path):
                    if path_name == "train":
                        train_path = alt_path
                    elif path_name == "valid":
                        valid_path = alt_path
                    else:
                        test_path = alt_path
                    print(f"Found alternative {path_name} directory: {alt_path}")
                    break

    # Create datasets
    train_dataset = WormDataset(train_path, transform=transform_train)
    val_dataset = WormDataset(valid_path, transform=transform_valtest)
    test_dataset = WormDataset(test_path, transform=transform_valtest)

    # Compute class weights
    class_weights = compute_class_weights(train_dataset)

    # Create data loaders
    train_loader = data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True
    ) if len(train_dataset) > 0 else None

    val_loader = data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, drop_last=False
    ) if len(val_dataset) > 0 else None

    test_loader = data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, drop_last=False
    ) if len(test_dataset) > 0 else None

    # Print dataset sizes
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")
    print(f"Class weights: {class_weights}")

    return train_loader, val_loader, test_loader, class_weights