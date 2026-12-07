import os
import tempfile

os.environ["MPLCONFIGDIR"] = os.environ.get(
    "MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_cache")
)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib.pyplot as plt
import torch


def denormalize(image):
    """
    Convert normalized tensor back to image.
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image * std + mean
    image = image.clamp(0, 1)

    return image


def visualize_batch(images, labels, save_path="outputs/sample_batch.png", show_plot=False):

    os.makedirs(os.path.dirname(save_path) or "outputs", exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))

    axes = axes.flatten()

    num_samples = min(8, len(images))

    for i in range(num_samples):

        image = denormalize(images[i])

        image = image.permute(1, 2, 0).numpy()

        label = "Benign" if labels[i] == 0 else "Malignant"

        axes[i].imshow(image)
        axes[i].set_title(label)
        axes[i].axis("off")

    plt.tight_layout()

    plt.savefig(save_path)

    if show_plot:
        plt.show()

    plt.close(fig)