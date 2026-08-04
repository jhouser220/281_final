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
    phikon_grids = sub.add_parser("phikon-grids", help="Extract full 14 x 14 Phikon-v2 token grids")
    phikon_grids.add_argument("--batch-size", type=int, default=4)
    deep_variants = sub.add_parser("deep-variants", help="Train frozen-token Phikon spatial variants")
    deep_variants.add_argument("--epochs", type=int, default=30)
    deep_variants.add_argument("--batch-size", type=int, default=32)
    finetune = sub.add_parser("finetune-phikon", help="Fine-tune the final Phikon block with a spatial head")
    finetune.add_argument("--head", choices=("spatial_cnn", "multiscale_pyramid"), default="multiscale_pyramid")
    finetune.add_argument("--epochs", type=int, default=5)
    finetune.add_argument("--batch-size", type=int, default=2)
    cache_pixels = sub.add_parser("cache-phikon-pixels", help="Cache normalized Phikon inputs for fine-tuning")
    cache_pixels.add_argument("--batch-size", type=int, default=32)
    dense = sub.add_parser("dense-train", help="Train literature-aligned full-resolution instance model")
    dense.add_argument("--backbone", choices=("phikon_v2", "virchow2"), default="phikon_v2")
    dense.add_argument("--head", choices=("simple_seg", "unetr"), default="simple_seg")
    dense.add_argument("--epochs", type=int, default=8)
    dense.add_argument("--batch-size", type=int, default=2)
    dense.add_argument("--accumulation-steps", type=int, default=8)
    dense.add_argument("--learning-rate", type=float, default=3e-5)
    dense.add_argument("--warmup-steps", type=int, default=1000)
    dense.add_argument("--schedule-steps", type=int, default=20000)
    dense.add_argument("--resume", action="store_true")
    dense.add_argument("--no-elastic", action="store_true")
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
    elif args.command == "phikon-grids":
        from src.phikon_spatial import extract_phikon_grid_embeddings
        print(extract_phikon_grid_embeddings(batch_size=args.batch_size))
    elif args.command == "deep-variants":
        from src.phikon_spatial import train_spatial_variants
        print(train_spatial_variants(epochs=args.epochs, batch_size=args.batch_size).to_string(index=False))
    elif args.command == "finetune-phikon":
        from src.phikon_finetune import finetune_phikon_last_block
        print(finetune_phikon_last_block(head_name=args.head, epochs=args.epochs, batch_size=args.batch_size))
    elif args.command == "cache-phikon-pixels":
        from src.phikon_cache import cache_phikon_pixel_values
        print(cache_phikon_pixel_values(batch_size=args.batch_size))
    elif args.command == "dense-train":
        from src.dense_phenotyping import train_dense_model
        print(train_dense_model(
            backbone=args.backbone, head_name=args.head, epochs=args.epochs,
            batch_size=args.batch_size, accumulation_steps=args.accumulation_steps,
            learning_rate=args.learning_rate, warmup_steps=args.warmup_steps,
            schedule_steps=args.schedule_steps, resume=args.resume,
            elastic_augmentation=not args.no_elastic,
        ))
    elif args.command == "report":
        from report.build_report import build_report
        print(build_report())


if __name__ == "__main__":
    main()
