"""Exported analysis. Run from the repository root; see README.md."""

import os
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import skimage
import torch
import torch.nn as nn
from PIL import Image

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PROJECT_DIR = Path(os.environ.get("BREAKHIS_DIR", "outputs/breakhis"))

for folder in ["data", "metadata", "results", "figures", "models"]:
    (PROJECT_DIR / folder).mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Scikit-image:", skimage.__version__)
print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\nProject folder:", PROJECT_DIR)
print("Setup complete.")

import requests
import tarfile
from tqdm.auto import tqdm

DATA_URL = "https://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz"

archive_path = PROJECT_DIR / "data" / "BreaKHis_v1.tar.gz"
image_dir = PROJECT_DIR / "data" / "images_40x"
image_dir.mkdir(parents=True, exist_ok=True)

# Download to a temporary file so an interrupted download
# will not be mistaken for a complete archive.
if not archive_path.exists():
    temporary_path = archive_path.with_suffix(".download")

    with requests.get(DATA_URL, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        total_bytes = int(response.headers.get("content-length", 0))

        with open(temporary_path, "wb") as output_file:
            with tqdm(
                total=total_bytes or None,
                unit="B",
                unit_scale=True,
                desc="Downloading BreaKHis",
            ) as progress:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output_file.write(chunk)
                        progress.update(len(chunk))

    temporary_path.replace(archive_path)
else:
    print("Using existing archive:", archive_path.name)

# Extract regular PNG files from the 40X folders only.
with tarfile.open(archive_path, "r:gz") as archive:
    members = [
        member
        for member in archive.getmembers()
        if member.isfile()
        and member.name.lower().endswith(".png")
        and "40x" in {
            part.lower() for part in Path(member.name).parts
        }
    ]

    if not members:
        raise ValueError("No 40X PNG images found in the archive.")

    filenames = [Path(member.name).name for member in members]
    if len(filenames) != len(set(filenames)):
        raise ValueError("Duplicate filenames found; inspect before extraction.")

    for member in tqdm(members, desc="Extracting 40X images"):
        destination = image_dir / Path(member.name).name

        with archive.extractfile(member) as source:
            with open(destination, "wb") as output_file:
                while chunk := source.read(1024 * 1024):
                    output_file.write(chunk)

image_paths = sorted(image_dir.glob("*.png"))

print("\n40X images extracted:", len(image_paths))
print("Image folder:", image_dir)
print("\nFirst three filenames:")
for path in image_paths[:3]:
    print(path.name)

import hashlib
import re
from tqdm.auto import tqdm

# Example: SOB_B_A-14-22549AB-40-001.png
filename_pattern = re.compile(
    r"^SOB_(?P<class_code>B|M)_(?P<subtype>[A-Z]+)-"
    r"(?P<year>\d{2})-(?P<patient_code>[^-]+)-"
    r"(?P<magnification>\d+)-(?P<image_number>\d+)\.png$",
    re.IGNORECASE,
)

records = []
problems = []

for path in tqdm(image_paths, desc="Checking images"):
    match = filename_pattern.fullmatch(path.name)

    if match is None:
        problems.append({
            "filename": path.name,
            "problem": "Unexpected filename format",
        })
        continue

    info = match.groupdict()

    try:
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            mode = image.mode
            rgb_pixels = np.asarray(image.convert("RGB"))

        # Hash decoded pixels to detect identical image content.
        digest = hashlib.sha256()
        digest.update(str(rgb_pixels.shape).encode())
        digest.update(rgb_pixels.tobytes())

        records.append({
            "filename": path.name,
            "path": str(path),
            "patient_id": f"{info['year']}-{info['patient_code']}",
            "subtype": info["subtype"].upper(),
            "label": int(info["class_code"].upper() == "M"),
            "magnification": int(info["magnification"]),
            "width": width,
            "height": height,
            "mode": mode,
            "pixel_hash": digest.hexdigest(),
        })

    except Exception as error:
        problems.append({
            "filename": path.name,
            "problem": str(error),
        })

metadata = pd.DataFrame(records)
qc_problems = pd.DataFrame(
    problems, columns=["filename", "problem"]
)

metadata.to_csv(
    PROJECT_DIR / "metadata" / "image_metadata_qc.csv",
    index=False,
)
qc_problems.to_csv(
    PROJECT_DIR / "metadata" / "qc_problems.csv",
    index=False,
)

if metadata.empty:
    raise ValueError("No images passed the checks.")

class_summary = (
    metadata.groupby("label")
    .agg(
        Images=("filename", "size"),
        Patients=("patient_id", "nunique"),
    )
    .rename(index={0: "Benign", 1: "Malignant"})
)

patient_conflicts = (
    metadata.groupby("patient_id")["label"].nunique().gt(1).sum()
)
duplicate_rows = metadata.duplicated("pixel_hash").sum()
duplicate_label_conflicts = (
    metadata.groupby("pixel_hash")["label"].nunique().gt(1).sum()
)

print("\nClass summary:")
print(class_summary.to_string())

print("\nTotal images:", len(metadata))
print("Unique patients:", metadata["patient_id"].nunique())
print("Files with problems:", len(qc_problems))
print("Duplicate image rows:", duplicate_rows)
print("Identical images with conflicting labels:", duplicate_label_conflicts)
print("Patients with conflicting labels:", patient_conflicts)

print("\nImage dimensions and counts:")
print(
    metadata.groupby(["width", "height", "mode"])
    .size()
    .to_string()
)

if not qc_problems.empty:
    print("\nProblems:")
    print(qc_problems.to_string(index=False))

from sklearn.model_selection import train_test_split

# Retain one copy of each identical image.
clean_metadata = (
    metadata.sort_values("filename")
    .drop_duplicates(subset="pixel_hash", keep="first")
    .reset_index(drop=True)
    .copy()
)

# One row per patient for stratified splitting.
patients = (
    clean_metadata[["patient_id", "label"]]
    .drop_duplicates()
    .sort_values("patient_id")
    .reset_index(drop=True)
)

train_patients, remaining_patients = train_test_split(
    patients,
    test_size=0.40,
    random_state=SEED,
    stratify=patients["label"],
)

val_patients, test_patients = train_test_split(
    remaining_patients,
    test_size=0.50,
    random_state=SEED,
    stratify=remaining_patients["label"],
)

split_mapping = {}

for split_name, patient_table in [
    ("Training", train_patients),
    ("Validation", val_patients),
    ("Test", test_patients),
]:
    for patient_id in patient_table["patient_id"]:
        split_mapping[patient_id] = split_name

clean_metadata["split"] = clean_metadata["patient_id"].map(split_mapping)

# Verify complete assignment and absence of leakage.
assert clean_metadata["split"].notna().all()
assert clean_metadata.groupby("patient_id")["split"].nunique().max() == 1
assert clean_metadata.groupby("pixel_hash")["split"].nunique().max() == 1
assert not clean_metadata["pixel_hash"].duplicated().any()

train_df = clean_metadata.query("split == 'Training'").copy()
val_df = clean_metadata.query("split == 'Validation'").copy()
test_df = clean_metadata.query("split == 'Test'").copy()

split_summary = (
    clean_metadata.groupby(["split", "label"])
    .agg(
        Images=("filename", "size"),
        Patients=("patient_id", "nunique"),
    )
    .rename(index={0: "Benign", 1: "Malignant"}, level="label")
    .reindex(["Training", "Validation", "Test"], level="split")
)

clean_metadata.to_csv(
    PROJECT_DIR / "metadata" / "image_metadata_splits.csv",
    index=False,
)

split_summary.to_csv(
    PROJECT_DIR / "results" / "split_summary.csv"
)

print("Duplicate rows removed:", len(metadata) - len(clean_metadata))
print("Images retained:", len(clean_metadata))
print("\nSplit summary:")
print(split_summary.to_string())
print("\nPatient and duplicate leakage checks passed.")

fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for row, (label, class_name) in enumerate([
    (0, "Benign"),
    (1, "Malignant"),
]):
    # Choose images from four different training patients.
    examples = (
        train_df[train_df["label"] == label]
        .sort_values("filename")
        .drop_duplicates("patient_id")
        .sample(n=4, random_state=SEED)
    )

    for col, (_, record) in enumerate(examples.iterrows()):
        with Image.open(record["path"]) as image:
            axes[row, col].imshow(image.convert("RGB"))

        axes[row, col].set_title(
            f"{class_name} | {record['subtype']}\n"
            f"Patient {record['patient_id']}",
            fontsize=9,
        )
        axes[row, col].axis("off")

fig.suptitle("Representative BreaKHis 40× training images", fontsize=14)
plt.tight_layout()

figure_path = PROJECT_DIR / "figures" / "training_image_examples.png"
plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.show()

print("Saved:", figure_path)

from skimage.color import rgb2gray
from skimage.feature import (
    local_binary_pattern,
    graycomatrix,
    graycoprops,
)
from tqdm.auto import tqdm

IMAGE_SIZE = (128, 128)

def extract_features(image_path):
    with Image.open(image_path) as image:
        image = image.convert("RGB").resize(
            IMAGE_SIZE,
            resample=Image.Resampling.BILINEAR,
        )
        rgb = np.asarray(image, dtype=np.uint8)

    features = {}

    # Six color features, using pixel values between 0 and 1.
    rgb_scaled = rgb.astype(np.float32) / 255.0

    for channel_index, channel_name in enumerate(["red", "green", "blue"]):
        channel = rgb_scaled[:, :, channel_index]
        features[f"{channel_name}_mean"] = float(channel.mean())
        features[f"{channel_name}_std"] = float(channel.std())

    gray = np.round(rgb2gray(rgb) * 255).astype(np.uint8)

    # Ten normalized local binary pattern histogram features.
    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform",
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(11),
    )
    histogram = histogram.astype(np.float64)
    histogram /= histogram.sum()

    for index, value in enumerate(histogram):
        features[f"lbp_{index}"] = float(value)

    # Quantize grayscale to 32 levels for efficient texture calculation.
    gray_quantized = (gray // 8).astype(np.uint8)

    glcm = graycomatrix(
        gray_quantized,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )

    # Average across angles, retaining each distance separately.
    properties = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM",
    ]

    for property_name in properties:
        values = graycoprops(glcm, property_name)

        for distance_index, distance in enumerate([1, 3]):
            features[f"glcm_{property_name}_d{distance}"] = float(
                values[distance_index].mean()
            )

    return features


feature_records = [
    extract_features(path)
    for path in tqdm(
        clean_metadata["path"],
        desc="Extracting image features",
    )
]

feature_df = pd.DataFrame(feature_records)
feature_columns = feature_df.columns.tolist()

assert np.isfinite(feature_df.to_numpy()).all()

analysis_df = pd.concat(
    [
        clean_metadata.reset_index(drop=True),
        feature_df.reset_index(drop=True),
    ],
    axis=1,
)

analysis_df.to_csv(
    PROJECT_DIR / "metadata" / "image_features_splits.csv",
    index=False,
)

X_train = analysis_df.loc[
    analysis_df["split"] == "Training", feature_columns
].copy()
y_train = analysis_df.loc[
    analysis_df["split"] == "Training", "label"
].to_numpy()

X_val = analysis_df.loc[
    analysis_df["split"] == "Validation", feature_columns
].copy()
y_val = analysis_df.loc[
    analysis_df["split"] == "Validation", "label"
].to_numpy()

print("Features per image:", len(feature_columns))
print("Training feature matrix:", X_train.shape)
print("Validation feature matrix:", X_val.shape)
print("All feature values are finite.")
print("Saved: image_features_splits.csv")

import time
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

def classification_metrics(y_true, probabilities):
    predictions = (np.asarray(probabilities) >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
    }


candidates = []

# Scaling is fitted only on training images within each pipeline.
for C in [0.1, 1.0, 10.0]:
    estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED,
        )),
    ])

    candidates.append((
        "Logistic regression",
        f"C={C}",
        estimator,
    ))

for max_depth in [None, 10]:
    for min_samples_leaf in [1, 3]:
        estimator = RandomForestClassifier(
            n_estimators=300,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )

        candidates.append((
            "Random forest",
            f"max_depth={max_depth}, min_samples_leaf={min_samples_leaf}",
            estimator,
        ))


validation_records = []
best_models = {}
best_validation_f1 = {}

for model_name, settings, estimator in candidates:
    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    positive_index = list(estimator.classes_).index(1)
    probabilities = estimator.predict_proba(X_val)[:, positive_index]
    metrics = classification_metrics(y_val, probabilities)

    validation_records.append({
        "model": model_name,
        "settings": settings,
        "fit_seconds": fit_seconds,
        **metrics,
    })

    # Keep the first candidate if F1 scores tie.
    if metrics["f1"] > best_validation_f1.get(model_name, -1):
        best_validation_f1[model_name] = metrics["f1"]
        best_models[model_name] = estimator


validation_results = pd.DataFrame(validation_records)

validation_results.to_csv(
    PROJECT_DIR / "results" / "traditional_model_validation.csv",
    index=False,
)

for model_name, estimator in best_models.items():
    filename = (
        "logistic_regression.joblib"
        if model_name == "Logistic regression"
        else "random_forest.joblib"
    )

    joblib.dump(
        {
            "model": estimator,
            "feature_columns": feature_columns,
            "image_size": IMAGE_SIZE,
            "seed": SEED,
        },
        PROJECT_DIR / "models" / filename,
    )

print("Validation results:")
print(validation_results.round(4).to_string(index=False))

print("\nSelected validation F1:")
for model_name, score in best_validation_f1.items():
    print(f"{model_name}: {score:.4f}")

print("\nSelected models saved.")

from torch.utils.data import Dataset, DataLoader

class BreastImageDataset(Dataset):
    def __init__(self, dataframe, augment=False):
        self.records = dataframe.reset_index(drop=True).copy()
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records.iloc[index]

        with Image.open(record["path"]) as image:
            image = image.convert("RGB").resize(
                IMAGE_SIZE,
                resample=Image.Resampling.BILINEAR,
            )
            pixels = np.asarray(image, dtype=np.uint8).copy()

        # Augment training images only.
        if self.augment:
            if torch.rand(1).item() < 0.5:
                pixels = np.flip(pixels, axis=1)
            if torch.rand(1).item() < 0.5:
                pixels = np.flip(pixels, axis=0)

        pixels = np.ascontiguousarray(pixels)
        image_tensor = (
            torch.from_numpy(pixels)
            .permute(2, 0, 1)
            .float()
            / 255.0
        )

        return image_tensor, int(record["label"])


BATCH_SIZE = 32

train_dataset = BreastImageDataset(train_df, augment=True)
val_dataset = BreastImageDataset(val_df, augment=False)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


class BreastCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

cnn_model = BreastCNN().to(device)

# Compute loss weights using training labels only.
class_counts = np.bincount(
    train_df["label"].to_numpy(), minlength=2
)
class_weights = len(train_df) / (2.0 * class_counts)

cnn_criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device,
    )
)

cnn_optimizer = torch.optim.Adam(
    cnn_model.parameters(),
    lr=0.001,
)

cnn_model.eval()
with torch.no_grad():
    example_output = cnn_model(
        torch.zeros(4, 3, 128, 128, device=device)
    )

print(cnn_model)
print(
    "\nTrainable parameters:",
    f"{sum(p.numel() for p in cnn_model.parameters() if p.requires_grad):,}"
)
print("Class weights [benign, malignant]:", class_weights)
print("Output shape:", example_output.shape)
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

import copy
import json
import time

def run_cnn_epoch(loader, training=False):
    cnn_model.train(training)

    loss_total = 0.0
    weight_total = 0.0
    all_labels = []
    all_probabilities = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        if training:
            cnn_optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = cnn_model(images)
            loss = cnn_criterion(logits, labels)

            if training:
                loss.backward()
                cnn_optimizer.step()

        # Aggregate weighted cross-entropy correctly across batches.
        batch_weight = cnn_criterion.weight[labels].sum().item()
        loss_total += loss.item() * batch_weight
        weight_total += batch_weight

        probabilities = torch.softmax(
            logits.detach(), dim=1
        )[:, 1]

        all_labels.extend(labels.cpu().numpy())
        all_probabilities.extend(probabilities.cpu().numpy())

    metrics = classification_metrics(
        np.asarray(all_labels),
        np.asarray(all_probabilities),
    )
    metrics["loss"] = loss_total / weight_total
    return metrics


MAX_EPOCHS = 30
PATIENCE = 5

cnn_history = []
best_f1 = -1.0
best_epoch = None
best_state = None
epochs_without_improvement = 0

if device.type == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

for epoch in range(1, MAX_EPOCHS + 1):
    train_metrics = run_cnn_epoch(train_loader, training=True)
    val_metrics = run_cnn_epoch(val_loader, training=False)

    cnn_history.append({
        "epoch": epoch,
        **{f"train_{k}": v for k, v in train_metrics.items()},
        **{f"val_{k}": v for k, v in val_metrics.items()},
    })

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train loss: {train_metrics['loss']:.4f}, "
        f"F1: {train_metrics['f1']:.4f} | "
        f"Val loss: {val_metrics['loss']:.4f}, "
        f"F1: {val_metrics['f1']:.4f}, "
        f"Recall: {val_metrics['recall']:.4f}"
    )

    if val_metrics["f1"] > best_f1:
        best_f1 = val_metrics["f1"]
        best_epoch = epoch
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in cnn_model.state_dict().items()
        }
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": best_state,
                "best_epoch": best_epoch,
                "best_validation_f1": best_f1,
                "image_size": IMAGE_SIZE,
                "class_weights": class_weights.tolist(),
                "seed": SEED,
            },
            PROJECT_DIR / "models" / "breast_cnn_best.pt",
        )
    else:
        epochs_without_improvement += 1

    # Save progress after every completed epoch.
    pd.DataFrame(cnn_history).to_csv(
        PROJECT_DIR / "results" / "cnn_training_history.csv",
        index=False,
    )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping: validation F1 stopped improving.")
        break

if device.type == "cuda":
    torch.cuda.synchronize()

cnn_training_seconds = time.perf_counter() - start_time

cnn_model.load_state_dict(best_state)
cnn_model.eval()

with open(
    PROJECT_DIR / "results" / "cnn_training_summary.json", "w"
) as file:
    json.dump({
        "best_epoch": best_epoch,
        "best_validation_f1": float(best_f1),
        "epochs_completed": len(cnn_history),
        "training_seconds": cnn_training_seconds,
        "trainable_parameters": sum(
            p.numel()
            for p in cnn_model.parameters()
            if p.requires_grad
        ),
    }, file, indent=2)

print(f"\nRestored best model from epoch {best_epoch}")
print(f"Best validation F1: {best_f1:.4f}")
print(f"Training time: {cnn_training_seconds:.1f} seconds")
print("Checkpoint and training history saved.")

from sklearn.metrics import confusion_matrix

# Prepare test images without augmentation.
test_dataset = BreastImageDataset(test_df, augment=False)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

# Use the restored CNN; do not recreate or retrain it.
cnn_model.eval()
cnn_test_probabilities = []
cnn_test_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        logits = cnn_model(images.to(device))
        probabilities = torch.softmax(logits, dim=1)[:, 1]

        cnn_test_probabilities.extend(probabilities.cpu().numpy())
        cnn_test_labels.extend(labels.numpy())

cnn_test_probabilities = np.asarray(cnn_test_probabilities)
cnn_test_labels = np.asarray(cnn_test_labels)

# Match traditional-model features to the exact CNN image order.
test_feature_rows = (
    analysis_df.set_index("filename")
    .loc[test_df["filename"].tolist()]
)

assert np.array_equal(
    cnn_test_labels,
    test_feature_rows["label"].to_numpy(),
)

probabilities_by_model = {}

for model_name, estimator in best_models.items():
    positive_index = list(estimator.classes_).index(1)
    probabilities_by_model[model_name] = estimator.predict_proba(
        test_feature_rows[feature_columns]
    )[:, positive_index]

probabilities_by_model["CNN"] = cnn_test_probabilities

breakhis_test_predictions = test_df[
    ["filename", "patient_id", "label"]
].reset_index(drop=True).rename(columns={"label": "true_label"})

records = []

for model_name, probabilities in probabilities_by_model.items():
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        cnn_test_labels, predictions, labels=[0, 1]
    ).ravel()

    prefix = model_name.lower().replace(" ", "_")
    breakhis_test_predictions[f"{prefix}_prob"] = probabilities
    breakhis_test_predictions[f"{prefix}_pred"] = predictions

    records.append({
        "model": model_name,
        **classification_metrics(cnn_test_labels, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

breakhis_test_results = pd.DataFrame(records)

breakhis_test_results.to_csv(
    PROJECT_DIR / "results" / "breakhis_test_metrics.csv",
    index=False,
)
breakhis_test_predictions.to_csv(
    PROJECT_DIR / "results" / "breakhis_test_predictions.csv",
    index=False,
)

print("BreaKHis held-out test results:")
print(breakhis_test_results.round(4).to_string(index=False))
print("\nMetrics and predictions saved.")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

colors = ["#9ecae1", "#74c476", "#756bb1"]

for axis, metric, title in zip(
    axes,
    ["accuracy", "recall", "f1"],
    ["Accuracy", "Malignant-class recall", "Malignant-class F1"],
):
    values = breakhis_test_results[metric]
    bars = axis.bar(
        breakhis_test_results["model"],
        values,
        color=colors,
    )

    axis.set_ylim(0, 1.05)
    axis.set_title(title)
    axis.tick_params(axis="x", labelsize=8)

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}",
            ha="center",
        )

fig.suptitle("Supplementary BreaKHis analysis: held-out test performance")
plt.tight_layout()
plt.savefig(
    PROJECT_DIR / "figures" / "breakhis_test_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()

print("Saved breakhis_test_comparison.png")

from sklearn.metrics import f1_score

predictions = breakhis_test_predictions.reset_index(drop=True)
patient_labels = predictions.groupby("patient_id")["true_label"].agg(
    ["first", "nunique"]
)
assert patient_labels["nunique"].eq(1).all()

benign_patients = patient_labels.index[
    patient_labels["first"] == 0
].to_numpy()
malignant_patients = patient_labels.index[
    patient_labels["first"] == 1
].to_numpy()

patient_rows = {
    patient: np.flatnonzero(
        predictions["patient_id"].to_numpy() == patient
    )
    for patient in patient_labels.index
}

labels = predictions["true_label"].to_numpy()
cnn_predictions = predictions["cnn_pred"].to_numpy()

comparisons = {
    "CNN minus logistic regression":
        predictions["logistic_regression_pred"].to_numpy(),
    "CNN minus random forest":
        predictions["random_forest_pred"].to_numpy(),
}

rng = np.random.default_rng(SEED)
differences = {name: [] for name in comparisons}

for _ in range(5000):
    # Preserve the number of patients in each diagnostic group.
    sampled_patients = np.concatenate([
        rng.choice(
            benign_patients,
            size=len(benign_patients),
            replace=True,
        ),
        rng.choice(
            malignant_patients,
            size=len(malignant_patients),
            replace=True,
        ),
    ])

    # Repeated patients contribute their full image group each time.
    rows = np.concatenate([
        patient_rows[patient] for patient in sampled_patients
    ])

    cnn_f1 = f1_score(labels[rows], cnn_predictions[rows])

    for name, baseline_predictions in comparisons.items():
        baseline_f1 = f1_score(
            labels[rows], baseline_predictions[rows]
        )
        differences[name].append(cnn_f1 - baseline_f1)

records = []

for name, baseline_predictions in comparisons.items():
    lower, upper = np.percentile(differences[name], [2.5, 97.5])

    records.append({
        "comparison": name,
        "F1_improvement": (
            f1_score(labels, cnn_predictions)
            - f1_score(labels, baseline_predictions)
        ),
        "CI_95_lower": lower,
        "CI_95_upper": upper,
    })

breakhis_bootstrap_results = pd.DataFrame(records)

breakhis_bootstrap_results.to_csv(
    PROJECT_DIR / "results" / "breakhis_patient_bootstrap.csv",
    index=False,
)

print(breakhis_bootstrap_results.round(4).to_string(index=False))
