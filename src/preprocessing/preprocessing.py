"""
Combined preprocessing module - concatenation of all files in src/preprocessing
Includes: data_augmentor, dataset_splitter, enhanced_augmentor,
mtcnn_face_detector, preprocessing_pipeline, pytorch_dataset
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from typing import Optional, Tuple
import argparse
from pathlib import Path
import os
import json
import shutil
from typing import Dict, List
from collections import Counter
import random


class DataAugmentor:
    def __init__(self, mode: str = 'train', image_size: int = 224, fairness_mode: bool = True):
        self.mode = mode
        self.image_size = image_size
        self.fairness_mode = fairness_mode
        self.transform = self._create_transform()

    def _create_transform(self):
        if self.mode == 'train':
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=20, p=0.6),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
                A.RandomShadow(p=0.3),
                A.RandomFog(p=0.2),
                A.GridDistortion(p=0.3),
                A.ElasticTransform(p=0.3),
                A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.5),
                A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.5),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.GaussianBlur(blur_limit=(3, 5), p=0.3),
                A.MotionBlur(blur_limit=5, p=0.2),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                A.CLAHE(clip_limit=2.0, p=0.3),
                A.ImageCompression(quality_lower=85, quality_upper=100, p=0.3),
                A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.2),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

    def apply_skin_tone_augmentation(self, image: np.ndarray, skin_tone_type: int) -> np.ndarray:
        adjustments = {1: {'brightness': 0.0, 'contrast': 0.05}, 2: {'brightness': -0.05, 'contrast': 0.05}, 3: {'brightness': 0.0, 'contrast': 0.0}, 4: {'brightness': 0.0, 'contrast': 0.0}, 5: {'brightness': 0.05, 'contrast': -0.05}, 6: {'brightness': 0.1, 'contrast': -0.05}}
        adj = adjustments.get(skin_tone_type, {'brightness': 0.0, 'contrast': 0.0})
        augmenter = A.Compose([A.RandomBrightnessContrast(brightness_limit=(adj['brightness'], adj['brightness']), contrast_limit=(adj['contrast'], adj['contrast']), p=1.0)])
        return augmenter(image=image)['image']

    def __call__(self, image: np.ndarray) -> dict:
        return self.transform(image=image)


class DatasetSplitter:
    def __init__(self, train_ratio: float = 0.70, val_ratio: float = 0.15, test_ratio: float = 0.15, random_seed: int = 42):
        total = train_ratio + val_ratio + test_ratio
        assert abs(total - 1.0) < 1e-6, f"Ratios must sum to 1.0 (got {total})"
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed
        random.seed(random_seed)
        np.random.seed(random_seed)
        self.split_stats = {}

    def split_dataset(self, input_dir: str, output_dir: str, copy: bool = True) -> Dict:
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        if not input_path.exists():
            raise ValueError(f"Input directory not found: {input_dir}")
        class_dirs = [d for d in input_path.iterdir() if d.is_dir()]
        if not class_dirs:
            raise ValueError(f"No class directories found in {input_dir}")
        for class_dir in class_dirs:
            class_name = class_dir.name
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
            images = [f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in image_extensions]
            if not images:
                continue
            random.shuffle(images)
            n_total = len(images)
            n_train = int(n_total * self.train_ratio)
            n_val = int(n_total * self.val_ratio)
            n_test = n_total - n_train - n_val
            train_images = images[:n_train]
            val_images = images[n_train:n_train + n_val]
            test_images = images[n_train + n_val:]
            self.split_stats[class_name] = {'total': n_total, 'train': len(train_images), 'val': len(val_images), 'test': len(test_images)}
            for split_name, split_images in [('train', train_images), ('val', val_images), ('test', test_images)]:
                split_dir = output_path / split_name / class_name
                split_dir.mkdir(parents=True, exist_ok=True)
                for image in split_images:
                    dest = split_dir / image.name
                    if copy:
                        shutil.copy2(image, dest)
                    else:
                        shutil.move(str(image), str(dest))
        self._calculate_overall_stats()
        self._print_stats()
        stats_path = output_path.parent / 'metadata' / 'split_statistics.json'
        self._save_stats(stats_path)
        return self.split_stats

    def _calculate_overall_stats(self):
        total_train = sum(stats['train'] for stats in self.split_stats.values())
        total_val = sum(stats['val'] for stats in self.split_stats.values())
        total_test = sum(stats['test'] for stats in self.split_stats.values())
        total_all = sum(stats['total'] for stats in self.split_stats.values())
        self.split_stats['_overall'] = {'total': total_all, 'train': total_train, 'val': total_val, 'test': total_test, 'train_ratio': total_train / total_all if total_all > 0 else 0, 'val_ratio': total_val / total_all if total_all > 0 else 0, 'test_ratio': total_test / total_all if total_all > 0 else 0}

    def _print_stats(self):
        print("\n" + "="*80)
        print("DATASET SPLIT STATISTICS")
        print("="*80)
        for class_name, stats in self.split_stats.items():
            if class_name == '_overall':
                continue
            print(f"\n{class_name}:")
            print(f"  Total: {stats['total']}")
            print(f"  Train: {stats['train']} ({stats['train']/stats['total']*100:.1f}%)")
            print(f"  Val: {stats['val']} ({stats['val']/stats['total']*100:.1f}%)")
            print(f"  Test: {stats['test']} ({stats['test']/stats['total']*100:.1f}%)")
        if '_overall' in self.split_stats:
            overall = self.split_stats['_overall']
            print(f"\nOverall:")
            print(f"  Total: {overall['total']}")
            print(f"  Train: {overall['train']} ({overall['train_ratio']*100:.1f}%)")
            print(f"  Val: {overall['val']} ({overall['val_ratio']*100:.1f}%)")
            print(f"  Test: {overall['test']} ({overall['test_ratio']*100:.1f}%)")
        print("="*80)

    def _save_stats(self, output_path: Path):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(self.split_stats, f, indent=2)
        print(f"\nStatistics saved to: {output_path}")


import torch
import random

class EnhancedDataAugmentor:
    def __init__(self, mode: str = 'train', image_size: int = 224, use_mixup: bool = True, use_cutmix: bool = True, use_autoaugment: bool = True):
        self.mode = mode
        self.image_size = image_size
        self.use_mixup = use_mixup
        self.use_cutmix = use_cutmix
        self.use_autoaugment = use_autoaugment
        if mode == 'train':
            self.transform = self._create_train_transform()
        else:
            self.transform = self._create_val_transform()

    def _create_train_transform(self):
        transforms = [
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=20, p=0.6),
            A.Affine(scale=(0.8, 1.2), translate_percent=(-0.1, 0.1), rotate=(-20, 20), shear=(-10, 10), p=0.4),
            A.OneOf([A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0), A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=1.0), A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=1.0)], p=0.8),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.OneOf([A.GaussNoise(var_limit=(10.0, 50.0), p=1.0), A.ImageCompression(quality_lower=60, quality_upper=100, p=1.0), A.GaussianBlur(blur_limit=(3, 7), p=1.0), A.MotionBlur(blur_limit=7, p=1.0)], p=0.5),
            A.CoarseDropout(max_holes=8, max_height=32, max_width=32, min_holes=1, min_height=8, min_width=8, fill_value=0, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.3),
            A.RandomShadow(p=0.3),
            A.Resize(self.image_size, self.image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]
        return A.Compose(transforms)

    def _create_val_transform(self):
        return A.Compose([A.Resize(self.image_size, self.image_size), A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), ToTensorV2()])

    @staticmethod
    def mixup(images, labels, alpha=0.2):
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        batch_size = images.size(0)
        index = torch.randperm(batch_size).to(images.device)
        mixed_images = lam * images + (1 - lam) * images[index]
        labels_a, labels_b = labels, labels[index]
        return mixed_images, labels_a, labels_b, lam

    @staticmethod
    def cutmix(images, labels, alpha=1.0):
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1
        batch_size = images.size(0)
        index = torch.randperm(batch_size).to(images.device)
        _, _, H, W = images.shape
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        images[:, :, bby1:bby2, bbx1:bbx2] = images[index, :, bby1:bby2, bbx1:bbx2]
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        labels_a, labels_b = labels, labels[index]
        return images, labels_a, labels_b, lam

    @staticmethod
    def tta_transforms(image, num_transforms=5):
        augmented = [image]
        augmented.append(torch.flip(image, dims=[2]))
        if num_transforms >= 3:
            augmented.append(torch.flip(image, dims=[1]))
        if num_transforms >= 4:
            augmented.append(torch.flip(image, dims=[1, 2]))
        if num_transforms >= 5:
            brightened = image * 1.1
            augmented.append(torch.clamp(brightened, 0, 1))
        return augmented[:num_transforms]


try:
    from mtcnn import MTCNN
    MTCNN_AVAILABLE = True
except Exception:
    MTCNN_AVAILABLE = False
    print("Warning: MTCNN not available (TensorFlow/Keras compatibility issue or not installed).")


class MTCNNFaceDetector:
    def __init__(self, output_size: int = 224, confidence_threshold: float = 0.9, device: str = 'cpu'):
        if not MTCNN_AVAILABLE:
            raise ImportError("MTCNN not installed. Run: pip install mtcnn")
        self.output_size = output_size
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.detector = MTCNN(device=device.upper() + ':0')
        self.stats = {'total_processed': 0, 'faces_detected': 0, 'faces_saved': 0, 'failures': 0, 'low_confidence': 0}

    def detect_and_align(self, image_path: str):
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            detections = self.detector.detect_faces(image_rgb)
            if not detections:
                return None
            best_detection = max(detections, key=lambda x: x['confidence'])
            if best_detection['confidence'] < self.confidence_threshold:
                self.stats['low_confidence'] += 1
                return None
            x, y, w, h = best_detection['box']
            padding = int(max(w, h) * 0.2)
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = w + 2 * padding
            h = h + 2 * padding
            if w > h:
                diff = w - h
                y = max(0, y - diff // 2)
                h = w
            else:
                diff = h - w
                x = max(0, x - diff // 2)
                w = h
            face = image_rgb[y:y+h, x:x+w]
            face_resized = cv2.resize(face, (self.output_size, self.output_size), interpolation=cv2.INTER_LANCZOS4)
            detection_info = {'confidence': float(best_detection['confidence']), 'box': [int(x), int(y), int(w), int(h)], 'keypoints': best_detection['keypoints'], 'original_size': image.shape[:2]}
            return face_resized, detection_info
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None

    def process_directory(self, input_dir: str, output_dir: str, save_stats: Optional[str] = None):
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        if not input_path.exists():
            raise ValueError(f"Input directory not found: {input_dir}")
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.rglob(f'*{ext}'))
            image_files.extend(input_path.rglob(f'*{ext.upper()}'))
        for image_file in image_files:
            self.stats['total_processed'] += 1
            result = self.detect_and_align(str(image_file))
            if result is None:
                self.stats['failures'] += 1
                continue
            face, detection_info = result
            self.stats['faces_detected'] += 1
            relative_path = image_file.relative_to(input_path)
            output_file = output_path / relative_path
            output_file.parent.mkdir(parents=True, exist_ok=True)
            face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_file), face_bgr)
        self._print_stats()
        if save_stats:
            self._save_stats(save_stats)

    def _print_stats(self):
        print("\n" + "="*80)
        print("FACE DETECTION STATISTICS")
        print("="*80)
        print(f"Total images processed: {self.stats['total_processed']}")
        print(f"Faces detected: {self.stats['faces_detected']}")
        print(f"Faces saved: {self.stats['faces_saved']}")
        print(f"Failures: {self.stats['failures']}")
        print(f"Low confidence: {self.stats['low_confidence']}")
        if self.stats['total_processed'] > 0:
            success_rate = (self.stats['faces_saved'] / self.stats['total_processed']) * 100
            print(f"Success rate: {success_rate:.2f}%")

    def _save_stats(self, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(self.stats, f, indent=2)
        print(f"\nStatistics saved to: {output_path}")


import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from typing import Optional, Tuple, Callable


class MalnutritionDataset(Dataset):
    def __init__(self, data_dir: str, split: str = 'train', transform: Optional[Callable] = None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.split_dir = self.data_dir / split
        if not self.split_dir.exists():
            raise ValueError(f"Split directory not found: {self.split_dir}")
        self.class_names = sorted([d.name for d in self.split_dir.iterdir() if d.is_dir()])
        if not self.class_names:
            raise ValueError(f"No class directories found in {self.split_dir}")
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.class_names)}
        self.samples = []
        self._load_samples()
        print(f"Loaded {len(self.samples)} samples from {split} split")
        print(f"Classes: {self.class_names}")
        print(f"Class distribution: {self._get_class_distribution()}")

    def _load_samples(self):
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        for class_name in self.class_names:
            class_dir = self.split_dir / class_name
            class_idx = self.class_to_idx[class_name]
            for img_path in class_dir.iterdir():
                if img_path.suffix.lower() in image_extensions:
                    self.samples.append((str(img_path), class_idx))

    def _get_class_distribution(self):
        distribution = {cls: 0 for cls in self.class_names}
        for _, label in self.samples:
            class_name = self.class_names[label]
            distribution[class_name] += 1
        return distribution

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            image = transforms.ToTensor()(image)
            image = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image)
        return image, label


def calculate_class_weights(dataset: MalnutritionDataset) -> torch.Tensor:
    distribution = dataset._get_class_distribution()
    counts = np.array([distribution[cls] for cls in dataset.class_names])
    total = counts.sum()
    weights = total / (len(counts) * counts)
    weights = weights / weights.sum() * len(weights)
    return torch.FloatTensor(weights)


def create_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 4, pin_memory: bool = True, train_transform: Optional[Callable] = None, val_transform: Optional[Callable] = None) -> Tuple[dict, torch.Tensor]:
    train_dataset = MalnutritionDataset(data_dir=data_dir, split='train', transform=train_transform)
    val_dataset = MalnutritionDataset(data_dir=data_dir, split='val', transform=val_transform)
    test_dataset = MalnutritionDataset(data_dir=data_dir, split='test', transform=val_transform)
    class_weights = calculate_class_weights(train_dataset)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}
    print("\n" + "="*80)
    print("DATALOADERS CREATED")
    print("="*80)
    print(f"Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"Test: {len(test_dataset)} samples, {len(test_loader)} batches")
    print(f"\nClass weights: {class_weights}")
    print(f"Batch size: {batch_size}")
    print(f"Num workers: {num_workers}")
    print("="*80)
    return dataloaders, class_weights


# Public API
__all__ = [
    'DatasetSplitter',
    'DataAugmentor',
    'EnhancedDataAugmentor',
    'MTCNNFaceDetector',
    'MalnutritionDataset',
    'create_dataloaders',
    'calculate_class_weights'
]
