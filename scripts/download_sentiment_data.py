import argparse
import os
import pickle

from sklearn.datasets import fetch_20newsgroups
from datasets import load_dataset


def download_20newsgroups(output_root: str) -> None:
    dataset_dir = os.path.join(output_root, "20newsgroups")
    os.makedirs(dataset_dir, exist_ok=True)

    newsgroups = fetch_20newsgroups(subset="all", remove=())

    obj = {
        "data": newsgroups.data,
        "target": newsgroups.target,
        "target_names": newsgroups.target_names,
    }

    output_path = os.path.join(dataset_dir, "20newsgroups.pkl")
    with open(output_path, "wb") as f:
        pickle.dump(obj, f)

    print("✅ 20 Newsgroups downloaded.")
    print(f"   Documents: {len(newsgroups.data)}")
    print(f"   Categories: {len(newsgroups.target_names)}")
    print(f"   Saved to: {os.path.abspath(output_path)}")


def download_imdb(output_root: str) -> None:
    dataset_dir = os.path.join(output_root, "imdb")
    os.makedirs(dataset_dir, exist_ok=True)

    # Hugging Face datasets: https://huggingface.co/datasets/imdb
    ds = load_dataset("imdb")

    # Save in HF's native format (arrow) for later reload via `load_from_disk`
    ds.save_to_disk(dataset_dir)

    train_size = len(ds["train"])
    test_size = len(ds["test"])

    print("✅ IMDB dataset (Hugging Face) downloaded.")
    print(f"   Training samples: {train_size}")
    print(f"   Test samples: {test_size}")
    print(f"   Saved to: {os.path.abspath(dataset_dir)}")
    print("   Reload later with: `from datasets import load_from_disk; ds = load_from_disk(path)`")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NLP datasets")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["20newsgroups", "imdb"],
        help="Dataset to download",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Root output directory where dataset subfolders will be created",
    )

    args = parser.parse_args()
    output_root = args.output

    if args.dataset == "20newsgroups":
        download_20newsgroups(output_root)
    elif args.dataset == "imdb":
        download_imdb(output_root)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")


if __name__ == "__main__":
    main()
