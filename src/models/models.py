"""
Combined models module - concatenation of all files in src/models
Includes: cbam, resnet_backbone, multimodal_features, multitask_heads,
losses, malnutrition_model, model_manager
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Channel Attention Module
    """
    def __init__(self, in_channels: int, reduction_ratio: int = 16):
        super(ChannelAttention, self).__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction_ratio)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_channels // reduction_ratio, in_channels)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        avg_pool = self.avg_pool(x).view(x.size(0), -1)
        avg_out = self.fc2(self.relu(self.fc1(avg_pool)))
        max_pool = self.max_pool(x).view(x.size(0), -1)
        max_out = self.fc2(self.relu(self.fc1(max_pool)))
        out = avg_out + max_out
        attention = torch.sigmoid(out).unsqueeze(2).unsqueeze(3)
        return attention


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd"
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_pool, max_pool], dim=1)
        attention = torch.sigmoid(self.conv(concat))
        return attention


class CBAM(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int = 16, spatial_kernel: int = 7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        if alpha is not None:
            if isinstance(alpha, list):
                alpha = torch.tensor(alpha)
            self.alpha = alpha
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=logits.size(1)).float()
        p_t = (probs * targets_one_hot).sum(dim=1)
        focal_weight = (1 - p_t) ** self.gamma
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        focal_loss = focal_weight * ce_loss
        if self.alpha is not None:
            if self.alpha.device != logits.device:
                self.alpha = self.alpha.to(logits.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MultiTaskLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, loss_weights=None):
        super(MultiTaskLoss, self).__init__()
        self.severity_loss = FocalLoss(alpha=alpha, gamma=gamma)
        self.confidence_loss = nn.MSELoss()
        self.explainability_loss = nn.MSELoss()
        if loss_weights is None:
            self.loss_weights = {'severity': 0.7, 'confidence': 0.2, 'explainability': 0.1}
        else:
            self.loss_weights = loss_weights

    def forward(self, outputs, targets):
        severity_loss = self.severity_loss(outputs['severity_logits'], targets)
        probs = F.softmax(outputs['severity_logits'], dim=1)
        predicted = torch.argmax(probs, dim=1)
        confidence_targets = (predicted == targets).float().unsqueeze(1)
        confidence_loss = self.confidence_loss(outputs['confidence'], confidence_targets)
        explainability_targets = torch.ones_like(outputs['explainability'])
        explainability_loss = self.explainability_loss(outputs['explainability'], explainability_targets)
        total_loss = (
            self.loss_weights['severity'] * severity_loss +
            self.loss_weights['confidence'] * confidence_loss +
            self.loss_weights['explainability'] * explainability_loss
        )
        return {
            'total_loss': total_loss,
            'severity_loss': severity_loss,
            'confidence_loss': confidence_loss,
            'explainability_loss': explainability_loss
        }


from torchvision import models

class ResNet50WithCBAM(nn.Module):
    def __init__(self, pretrained: bool = True, num_classes: int = 2):
        super(ResNet50WithCBAM, self).__init__()
        resnet = models.resnet50(pretrained=pretrained)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.cbam3 = CBAM(in_channels=1024, reduction_ratio=16)
        self.cbam4 = CBAM(in_channels=2048, reduction_ratio=16)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = 2048

    def forward(self, x, return_features=False):
        x = self.conv1(x)
        x = self.maxpool(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x3 = self.cbam3(x3)
        x4 = self.layer4(x3)
        x4 = self.cbam4(x4)
        features = self.avgpool(x4).flatten(1)
        if return_features:
            return features, {'layer1': x1, 'layer2': x2, 'layer3': x3, 'layer4': x4}
        return features


import math
import numpy as np

class GaborFilterBank(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 512, num_orientations: int = 4, num_scales: int = 3, kernel_size: int = 7):
        super(GaborFilterBank, self).__init__()
        self.num_orientations = num_orientations
        self.num_scales = num_scales
        self.kernel_size = kernel_size
        num_filters = num_orientations * num_scales
        self.gabor_conv = nn.Conv2d(in_channels, num_filters, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self._init_gabor_filters()
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(num_filters, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(256, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def _init_gabor_filters(self):
        filters = []
        for scale in range(self.num_scales):
            sigma = 2.0 ** scale
            lambd = sigma * 2
            for orient in range(self.num_orientations):
                theta = orient * math.pi / self.num_orientations
                kernel = self._gabor_kernel(sigma, theta, lambd)
                filters.append(kernel)
        filters = torch.stack(filters)
        filters = filters.unsqueeze(1).repeat(1, 3, 1, 1)
        self.gabor_conv.weight.data = filters

    def _gabor_kernel(self, sigma, theta, lambd, gamma=0.5):
        k = self.kernel_size
        c = k // 2
        x = torch.arange(k, dtype=torch.float32) - c
        y = torch.arange(k, dtype=torch.float32) - c
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        x_theta = xx * math.cos(theta) + yy * math.sin(theta)
        y_theta = -xx * math.sin(theta) + yy * math.cos(theta)
        gaussian = torch.exp(-(x_theta**2 + gamma**2 * y_theta**2) / (2 * sigma**2))
        sinusoid = torch.cos(2 * math.pi * x_theta / lambd)
        gabor = gaussian * sinusoid
        gabor = gabor / gabor.sum()
        return gabor

    def forward(self, x):
        gabor_response = self.gabor_conv(x)
        features = self.feature_extractor(gabor_response).flatten(1)
        return features


class LBPFeatureExtractor(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 256):
        super(LBPFeatureExtractor, self).__init__()
        self.lbp_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        features = self.lbp_conv(x).flatten(1)
        return features


class MultiModalFeatureExtractor(nn.Module):
    def __init__(self, rgb_dim: int = 2048, gabor_dim: int = 512, lbp_dim: int = 256, fusion_dim: int = 1024):
        super(MultiModalFeatureExtractor, self).__init__()
        self.gabor_extractor = GaborFilterBank(out_channels=gabor_dim)
        self.lbp_extractor = LBPFeatureExtractor(out_channels=lbp_dim)
        total_dim = rgb_dim + gabor_dim + lbp_dim
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, image, rgb_features):
        gabor_features = self.gabor_extractor(image)
        lbp_features = self.lbp_extractor(image)
        combined = torch.cat([rgb_features, gabor_features, lbp_features], dim=1)
        fused = self.fusion(combined)
        return fused


class SeverityClassificationHead(nn.Module):
    def __init__(self, in_features: int = 1024, num_classes: int = 2):
        super(SeverityClassificationHead, self).__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


class ConfidenceEstimationHead(nn.Module):
    def __init__(self, in_features: int = 1024):
        super(ConfidenceEstimationHead, self).__init__()
        self.estimator = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.estimator(x)


class ExplainabilityHead(nn.Module):
    def __init__(self, in_features: int = 1024):
        super(ExplainabilityHead, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.attention(x)


class MultiTaskHeads(nn.Module):
    def __init__(self, in_features: int = 1024, num_classes: int = 2):
        super(MultiTaskHeads, self).__init__()
        self.severity_head = SeverityClassificationHead(in_features, num_classes)
        self.confidence_head = ConfidenceEstimationHead(in_features)
        self.explainability_head = ExplainabilityHead(in_features)

    def forward(self, x):
        return {
            'severity_logits': self.severity_head(x),
            'confidence': self.confidence_head(x),
            'explainability': self.explainability_head(x)
        }


class MalnutritionDetectionModel(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True, use_multimodal: bool = True):
        super(MalnutritionDetectionModel, self).__init__()
        self.use_multimodal = use_multimodal
        self.backbone = ResNet50WithCBAM(pretrained=pretrained)
        if use_multimodal:
            self.multimodal = MultiModalFeatureExtractor(rgb_dim=2048, gabor_dim=512, lbp_dim=256, fusion_dim=1024)
            task_input_dim = 1024
        else:
            task_input_dim = 2048
        self.task_heads = MultiTaskHeads(in_features=task_input_dim, num_classes=num_classes)
        self.dropout1 = nn.Dropout(0.6)
        self.dropout2 = nn.Dropout(0.5)

    def forward(self, x):
        rgb_features = self.backbone(x)
        if self.use_multimodal:
            features = self.multimodal(x, rgb_features)
        else:
            features = rgb_features
        outputs = self.task_heads(features)
        return outputs

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            probs = torch.softmax(outputs['severity_logits'], dim=1)
            predicted_class = torch.argmax(probs, dim=1)
            max_prob = torch.max(probs, dim=1)[0]
            return {
                'severity_class': predicted_class,
                'severity_probs': probs,
                'confidence': outputs['confidence'].squeeze(),
                'explainability': outputs['explainability'].squeeze(),
                'max_probability': max_prob
            }


from pathlib import Path

class ModelManager:
    def __init__(self, model=None):
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def create_model(self, num_classes: int = 2, pretrained: bool = True, use_multimodal: bool = True):
        self.model = MalnutritionDetectionModel(num_classes=num_classes, pretrained=pretrained, use_multimodal=use_multimodal)
        self.model = self.model.to(self.device)
        return self.model

    def load_model(self, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model = self.model.to(self.device)
        print(f"Model loaded from {checkpoint_path}")

    def save_model(self, save_path: str, epoch: int = None, optimizer=None, metrics: dict = None):
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {'model_state_dict': self.model.state_dict(), 'epoch': epoch, 'metrics': metrics}
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        torch.save(checkpoint, save_path)
        print(f"Model saved to {save_path}")

    def print_model_summary(self):
        print("="*80)
        print("MODEL ARCHITECTURE SUMMARY")
        print("="*80)
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        param_size = total_params * 4
        buffer_size = sum(b.numel() * b.element_size() for b in self.model.buffers())
        size_mb = (param_size + buffer_size) / (1024**2)
        print(f"Model size (float32): {size_mb:.2f} MB")
        print(f"Model size (float16): {size_mb/2:.2f} MB")
        print(f"Model size (int8): {size_mb/4:.2f} MB")
        print("\n" + "="*80)

    def export_to_onnx(self, output_path: str, input_shape: tuple = (1, 3, 224, 224)):
        self.model.eval()
        dummy_input = torch.randn(input_shape).to(self.device)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            input_names=['input'],
            output_names=['severity_logits', 'confidence', 'explainability'],
            dynamic_axes={'input': {0: 'batch_size'}, 'severity_logits': {0: 'batch_size'}, 'confidence': {0: 'batch_size'}, 'explainability': {0: 'batch_size'}},
            opset_version=11
        )
        print(f"Model exported to ONNX: {output_path}")


# Public API
__all__ = [
    'CBAM',
    'ChannelAttention',
    'SpatialAttention',
    'ResNet50WithCBAM',
    'GaborFilterBank',
    'LBPFeatureExtractor',
    'MultiModalFeatureExtractor',
    'SeverityClassificationHead',
    'ConfidenceEstimationHead',
    'ExplainabilityHead',
    'MultiTaskHeads',
    'MalnutritionDetectionModel',
    'FocalLoss',
    'MultiTaskLoss',
    'ModelManager'
]
