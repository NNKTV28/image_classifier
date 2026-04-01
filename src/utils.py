"""Auxiliary functions for the image classifier project."""

import os
import zipfile
import urllib.request

DATASET_URL = "https://storage.googleapis.com/datascience-materials/dogs-vs-cats.zip"
RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def downloadDataset(destinationFolder=RAW_DATA_DIR):
    os.makedirs(destinationFolder, exist_ok=True)
    zipPath = os.path.join(destinationFolder, "dogs-vs-cats.zip")

    if not os.path.exists(zipPath):
        print(f"Downloading dataset from {DATASET_URL}...")
        urllib.request.urlretrieve(DATASET_URL, zipPath)
        print("Download complete.")
    else:
        print("Dataset zip already exists, skipping download.")

    trainFolder = os.path.join(destinationFolder, "train")
    if not os.path.exists(trainFolder):
        print("Extracting dataset...")
        with zipfile.ZipFile(zipPath, "r") as zipRef:
            zipRef.extractall(destinationFolder)
        print("Extraction complete.")
    else:
        print("Dataset already extracted.")

    return trainFolder
