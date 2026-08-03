from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("features", help="Build canonical features and EDA figures")
    embed = sub.add_parser("embed", help="Extract complex pretrained features")
    embed.add_argument("--encoder", choices=("resnet18", "phikon_v2"), default="resnet18")
    embed.add_argument("--batch-size", type=int, default=None)
    experiments = sub.add_parser("experiments", help="Tune and evaluate two rubric classifiers")
    experiments.add_argument("--include-phikon", action="store_true")
    spaces = sub.add_parser("visualize", help="Generate PCA and t-SNE feature plots")
    spaces.add_argument("--include-phikon", action="store_true")
    advanced = sub.add_parser("advanced", help="Train the Phikon-v2 residual MLP probe")
    advanced.add_argument("--epochs", type=int, default=30)
    sub.add_parser("report", help="Build the DOCX and PDF report from current results")

    args = parser.parse_args()
    if args.command == "features":
        from src.project_pipeline import (build_processed_dataset,
                                          plot_dataset_variation,
                                          plot_feature_examples,
                                          plot_padding_variation)
        from src.rubric import ensure_subset_file
        import numpy as np
        summary = build_processed_dataset()
        data = np.load("data/processed/patch_dataset.npz", allow_pickle=True)
        ensure_subset_file(data, "data/processed/rubric_subset.npz")
        plot_feature_examples()
        plot_dataset_variation()
        plot_padding_variation()
        print(summary)
    elif args.command == "embed":
        from src.embeddings import extract_phikon_v2_embeddings, extract_resnet18_embeddings
        if args.encoder == "resnet18":
            print(extract_resnet18_embeddings(batch_size=args.batch_size or 256))
        else:
            print(extract_phikon_v2_embeddings(batch_size=args.batch_size or 2))
    elif args.command == "experiments":
        from src.rubric import run_experiments
        print(run_experiments(include_phikon=args.include_phikon).to_string(index=False))
    elif args.command == "visualize":
        from src.rubric import plot_feature_spaces
        plot_feature_spaces(include_phikon=args.include_phikon)
    elif args.command == "advanced":
        from src.advanced import train_advanced_probe
        print(train_advanced_probe(epochs=args.epochs))
    elif args.command == "report":
        from report.build_report import build_report
        print(build_report())


if __name__ == "__main__":
    main()
