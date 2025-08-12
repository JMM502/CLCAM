import os
import cv2
import torch.utils.data as data


class WormDataset(data.Dataset):
    def __init__(self, root: str, train: bool = True, transforms=None):
        assert os.path.exists(root), f"path '{root}' does not exist."
        if train:
            self.image_root = os.path.join(root, "training", "imgs")
            self.mask_root = os.path.join(root, "training", "masks")
        else:
            self.image_root = os.path.join(root, "test", "imgs")
            self.mask_root = os.path.join(root, "test", "masks")

        assert os.path.exists(self.image_root), f"path '{self.image_root}' does not exist."
        assert os.path.exists(self.mask_root), f"path '{self.mask_root}' does not exist."

        # Match image and mask filenames
        image_names = [p for p in os.listdir(self.image_root) if p.lower().endswith((".jpg", ".jpeg", ".png"))]
        mask_names = [p for p in os.listdir(self.mask_root) if p.lower().endswith((".png"))]
        assert len(image_names) > 0, f"Not found any images in {self.image_root}."

        self.images_path = []
        self.masks_path = []

        for image_name in image_names:
            # Create the expected mask name with "mask_" prefix
            base_name = os.path.splitext(image_name)[0]  # Get filename without extension
            mask_name = f"mask_{base_name}.png"  # Add mask_ prefix and .png extension

            if mask_name in mask_names:
                self.images_path.append(os.path.join(self.image_root, image_name))
                self.masks_path.append(os.path.join(self.mask_root, mask_name))
            else:
                print(f"Warning: {image_name} has no corresponding mask: {mask_name}")

        assert len(self.images_path) > 0, f"Not found any valid image-mask pairs."
        print(f"Found {len(self.images_path)} valid image-mask pairs.")

        self.transforms = transforms

    def __getitem__(self, idx):
        image_path = self.images_path[idx]
        mask_path = self.masks_path[idx]
        image = cv2.imread(image_path, flags=cv2.IMREAD_COLOR)
        assert image is not None, f"Failed to read image: {image_path}"
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # BGR -> RGB

        target = cv2.imread(mask_path, flags=cv2.IMREAD_GRAYSCALE)
        assert target is not None, f"Failed to read mask: {mask_path}"

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target

    def __len__(self):
        return len(self.images_path)

    @staticmethod
    def collate_fn(batch):
        images, targets = list(zip(*batch))
        batched_imgs = cat_list(images, fill_value=0)
        batched_targets = cat_list(targets, fill_value=0)
        return batched_imgs, batched_targets


def cat_list(images, fill_value=0):
    max_size = tuple(max(s) for s in zip(*[img.shape for img in images]))
    batch_shape = (len(images),) + max_size
    batched_imgs = images[0].new(*batch_shape).fill_(fill_value)
    for img, pad_img in zip(images, batched_imgs):
        pad_img[..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return batched_imgs


if __name__ == '__main__':
    train_dataset = WormDataset("./", train=True)
    print(f"Train dataset size: {len(train_dataset)}")

    val_dataset = WormDataset("./", train=False)
    print(f"Validation dataset size: {len(val_dataset)}")

    if len(train_dataset) > 0:
        i, t = train_dataset[0]
        print(f"Sample image shape: {i.shape}, mask shape: {t.shape}")