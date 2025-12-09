import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
from tqdm import tqdm
import numpy as np

CONFIG = {
    "LR": 1e-4,
    "EPOCHS": 50,
    "BATCH_SIZE": 8,
    "IMG_SIZE": 224,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",
    "ROOT_DIR": "../image",
    "MODEL_SAVE_PATH": "swin_unet_best.pth"
}


class PolypDataset(Dataset):
    def __init__(self, root_dir, subset="TrainDataset", transform=None):
        self.img_dir = os.path.join(root_dir, "EndoScene", subset, "images")
        self.mask_dir = os.path.join(root_dir, "EndoScene", subset, "masks")
        self.images = sorted(os.listdir(self.img_dir))
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        _, mask = cv2.threshold(mask, 127, 1.0, cv2.THRESH_BINARY)

        if self.transform:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]

        mask = mask.unsqueeze(0).float()

        return image, mask


class SwinUNet(nn.Module):
    def __init__(self, num_classes=1):
        super(SwinUNet, self).__init__()
        self.backbone = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=True,
            features_only=True
        )

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv1 = nn.Sequential(
            nn.Conv2d(768 + 384, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv2 = nn.Sequential(
            nn.Conv2d(384 + 192, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv3 = nn.Sequential(
            nn.Conv2d(192 + 96, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True)
        )

        self.final_up = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.final_conv = nn.Conv2d(96, num_classes, kernel_size=1)

    def forward(self, x):
        features = self.backbone(x)

        c1 = features[0].permute(0, 3, 1, 2)
        c2 = features[1].permute(0, 3, 1, 2)
        c3 = features[2].permute(0, 3, 1, 2)
        c4 = features[3].permute(0, 3, 1, 2)

        x = self.up1(c4)
        if x.size() != c3.size():
            x = nn.functional.interpolate(x, size=c3.shape[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, c3], dim=1)
        x = self.conv1(x)

        x = self.up2(x)
        if x.size() != c2.size():
            x = nn.functional.interpolate(x, size=c2.shape[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, c2], dim=1)
        x = self.conv2(x)

        x = self.up3(x)
        if x.size() != c1.size():
            x = nn.functional.interpolate(x, size=c1.shape[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, c1], dim=1)
        x = self.conv3(x)

        x = self.final_up(x)
        logits = self.final_conv(x)

        return logits


def train():
    train_transform = A.Compose([
        A.Resize(CONFIG["IMG_SIZE"], CONFIG["IMG_SIZE"]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.Resize(CONFIG["IMG_SIZE"], CONFIG["IMG_SIZE"]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

    train_dataset = PolypDataset(CONFIG["ROOT_DIR"], subset="TrainDataset", transform=train_transform)
    val_dataset = PolypDataset(CONFIG["ROOT_DIR"], subset="ValidationDataset", transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=2)

    model = SwinUNet().to(CONFIG["DEVICE"])
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["LR"])
    scaler = torch.amp.GradScaler('cuda')

    best_loss = float("inf")

    print(f"Start Training on {CONFIG['DEVICE']} with Swin-Tiny Backbone...")

    for epoch in range(CONFIG["EPOCHS"]):
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['EPOCHS']}")

        train_loss = 0
        for batch_idx, (data, targets) in enumerate(loop):
            data = data.to(CONFIG["DEVICE"])
            targets = targets.to(CONFIG["DEVICE"])

            with torch.amp.autocast('cuda'):
                predictions = model(data)
                loss = loss_fn(predictions, targets)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, targets in val_loader:
                data = data.to(CONFIG["DEVICE"])
                targets = targets.to(CONFIG["DEVICE"])
                predictions = model(data)
                loss = loss_fn(predictions, targets)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), CONFIG["MODEL_SAVE_PATH"])
            print("Model Saved!")


if __name__ == "__main__":
    train()
