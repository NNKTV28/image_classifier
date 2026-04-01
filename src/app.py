"""Main script for the Dogs vs Cats image classification project."""

import os
import shutil
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

IMAGE_SIZE = 200
BATCH_SIZE = 32
NUMBER_OF_EPOCHS = 10
LEARNING_RATE = 0.0001

RAW_TRAIN_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "dogs-vs-cats", "train")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
TRAIN_DIR = os.path.join(PROCESSED_DIR, "train")
TEST_DIR = os.path.join(PROCESSED_DIR, "test")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "vgg16_catdog_final.pth")


class VGG16CatDog(nn.Module):
    def __init__(self, numberOfClasses=2):
        super(VGG16CatDog, self).__init__()

        self.convolutionLayers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.classifierLayers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, numberOfClasses),
        )

    def forward(self, x):
        x = self.convolutionLayers(x)
        x = self.classifierLayers(x)
        return x


def organizeDataset():
    for split in [TRAIN_DIR, TEST_DIR]:
        for cls in ["dogs", "cats"]:
            os.makedirs(os.path.join(split, cls), exist_ok=True)

    existingFiles = []
    for cls in ["dogs", "cats"]:
        existingFiles.extend(os.listdir(os.path.join(TRAIN_DIR, cls)))

    if len(existingFiles) > 100:
        print("Dataset already organized. Skipping.")
        return

    allFiles = [f for f in os.listdir(RAW_TRAIN_DIR) if f.endswith(".jpg")]
    random.shuffle(allFiles)

    for fileName in allFiles:
        label = "dogs" if fileName.startswith("dog") else "cats"
        splitDir = TEST_DIR if random.random() < 0.2 else TRAIN_DIR
        shutil.copy2(
            os.path.join(RAW_TRAIN_DIR, fileName),
            os.path.join(splitDir, label, fileName)
        )

    print("Dataset organized into train/test splits.")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    organizeDataset()

    trainTransform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    testTransform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    trainDataset = datasets.ImageFolder(root=TRAIN_DIR, transform=trainTransform)
    testDataset = datasets.ImageFolder(root=TEST_DIR, transform=testTransform)
    trainLoader = DataLoader(trainDataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    testLoader = DataLoader(testDataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"Training samples: {len(trainDataset)}, Test samples: {len(testDataset)}")

    model = VGG16CatDog(numberOfClasses=2).to(device)
    lossFunction = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    bestAccuracy = 0.0

    for epoch in range(NUMBER_OF_EPOCHS):
        model.train()
        totalLoss = 0.0
        correctPredictions = 0
        totalSamples = 0

        for images, labels in trainLoader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = lossFunction(outputs, labels)
            loss.backward()
            optimizer.step()

            totalLoss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correctPredictions += (predicted == labels).sum().item()
            totalSamples += labels.size(0)

        trainAccuracy = correctPredictions / totalSamples

        model.eval()
        testCorrect = 0
        testTotal = 0
        with torch.no_grad():
            for images, labels in testLoader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                testCorrect += (predicted == labels).sum().item()
                testTotal += labels.size(0)

        testAccuracy = testCorrect / testTotal
        print(f"Epoch {epoch + 1}/{NUMBER_OF_EPOCHS} — Train Acc: {trainAccuracy:.4f}, Test Acc: {testAccuracy:.4f}")

        if testAccuracy > bestAccuracy:
            bestAccuracy = testAccuracy
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)

    print(f"\nBest test accuracy: {bestAccuracy:.4f}")
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
