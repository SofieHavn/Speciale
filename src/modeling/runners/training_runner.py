import argparse
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torchvision.models as models

from config import HENDRIX_USERS, LOCAL_USER_PATHS
from modeling.models.consistency_aware import ConsistencyAware
from modeling.models.simple_hierarchical import SimpleHierarchical
from modeling.models.vanilla_single import VanillaSingle
from modeling.runners.runner_data import load_runner_data
from modeling.train.ca_train import ConsistencyAwareTrainer
from modeling.train.vanilla_single_train import VanillaSingleTrainer


def _build_parser(model_choices):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--environment",
        choices=["local", "hendrix"],
        required=True,
    )
    parser.add_argument(
        "--domain",
        choices=["plants", "insects"],
        required=True,
        help="Select dataset domain.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--skip_training",
        "--skip-training",
        dest="skip_training",
        action="store_true",
        default=False,
    )
    parser.add_argument("--resume_epoch", type=int, default=None)
    parser.add_argument(
        "--early-stopping-metric",
        choices=("loss", "hier_macro_f1"),
        default="loss",
        help=(
            "Validation metric used for early stopping and best-checkpoint "
            "selection. The learning-rate scheduler still monitors loss."
        ),
    )
    parser.add_argument("--evaluate_at_epoch", type=int, default=None)
    parser.add_argument("--analyze", action="store_true", default=False)
    parser.add_argument("--test", action="store_true")
    parser.add_argument(
        "--compare-ca-predictions",
        action="store_true",
        help="Compare raw and ensembled CA metrics on the GBIF test set, without training.",
    )
    parser.add_argument(
        "--disable-test-time-ensemble",
        action="store_true",
        help="Use raw CA predictions for validation, test metrics, and analysis.",
    )
    parser.add_argument(
        "--alpha-de",
        type=float,
        default=0.5,
        help="Weight for direct evaluation (DE) loss component in CA model",
    )
    parser.add_argument(
        "--beta-in",
        type=float,
        default=0.5,
        help="Weight for induced consistency loss component in CA model",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Unique identifier for this training run",
    )
    if model_choices:
        parser.add_argument(
            "--model",
            choices=model_choices,
            required=True,
            help="Select the model architecture.",
        )
    return parser


def _build_model_and_trainer(model_type, args, data, device, checkpoint_dir):
    backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    if model_type == "ca":
        model = ConsistencyAware(backbone, data.class_counts, feature_size=512).to(device)
        model_name = "consistency_aware"
        optimizer = optim.SGD(
            [
                {"params": model.classifiers.parameters(), "lr": 0.1},
                {"params": model.scad_modules.parameters(), "lr": 0.1},
                {"params": model.features.parameters(), "lr": 0.01},
            ],
            momentum=0.9,
            weight_decay=5e-4,
        )
        trainer = ConsistencyAwareTrainer(
            model,
            optimizer,
            num_epochs=args.epochs,
            checkpoint_dir=checkpoint_dir / model_name,
            prediction_tree=data.prediction_tree,
            run_id=args.run_id,
            hierarchy_matrices=data.hierarchy_matrices,
            sample_counts=data.sample_counts,
            use_test_time_ensemble=not args.disable_test_time_ensemble,
            alpha_de=args.alpha_de,
            beta_in=args.beta_in,
            early_stopping_metric=args.early_stopping_metric,
        )
        return model_name, trainer

    if model_type == "vanilla":
        model = VanillaSingle(backbone, data.class_counts).to(device)
        model_name = "vanilla_single"
    elif model_type == "vanilla_small":
        model = VanillaSingle(backbone, data.class_counts).to(device)
        model_name = "vanilla_single_small"
    elif model_type == "spicy":
        model = SimpleHierarchical(
            backbone,
            data.class_counts,
            feature_size=512,
        ).to(device)
        model_name = "simple_hierarchical"
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    optimizer = optim.SGD(
        [
            {"params": model.order_classifier.parameters(), "lr": 0.1},
            {"params": model.family_classifier.parameters(), "lr": 0.1},
            {"params": model.genus_classifier.parameters(), "lr": 0.1},
            {"params": model.species_classifier.parameters(), "lr": 0.1},
            {"params": model.feature_projection.parameters(), "lr": 0.1},
            {"params": model.features.parameters(), "lr": 0.01},
        ],
        momentum=0.9,
        weight_decay=5e-4,
    )
    trainer = VanillaSingleTrainer(
        model,
        optimizer,
        num_epochs=args.epochs,
        checkpoint_dir=checkpoint_dir / model_name,
        prediction_tree=data.prediction_tree,
        run_id=args.run_id,
        early_stopping_metric=args.early_stopping_metric,
    )
    return model_name, trainer


def run_training_runner(model_choices=None):
    args = _build_parser(model_choices).parse_args()
    model_type = args.model if model_choices else "ca"
    if args.compare_ca_predictions:
        if model_type != "ca":
            raise ValueError("--compare-ca-predictions is only supported for CA.")
        if not args.skip_training or not args.test:
            raise ValueError(
                "--compare-ca-predictions requires both --skip_training and --test."
            )
    if args.disable_test_time_ensemble and model_type != "ca":
        raise ValueError("--disable-test-time-ensemble is only supported for CA.")
    args.low_res_prob = 0.3 if model_type == "vanilla_small" else 0.0 # this downsamples some of the images before upsampling them to simulate low-resolution images
    data = load_runner_data(
        args,
        include_ca_metadata=model_type == "ca",
    )

    print("Size of training dataset:", data.train_size)
    print("Size of validation dataset:", data.val_size)
    if args.test:
        for dataset_name, dataset_size in data.test_sizes.items():
            print(f"Size of test dataset ({dataset_name}):", dataset_size)
        for dataset_name, dataset_size in data.subset_test_sizes.items():
            print(f"Size of shared-species subset ({dataset_name}):", dataset_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"CUDA available: {torch.cuda.is_available()}", flush=True)
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        cudnn.benchmark = True

    data_dir = (
        Path(LOCAL_USER_PATHS[args.domain])
        if args.environment == "local"
        else Path("/home") / HENDRIX_USERS[args.domain] / args.domain
    )
    model_name, trainer = _build_model_and_trainer(
        model_type,
        args,
        data,
        device,
        data_dir / "checkpoints",
    )
    output_dir = data_dir / "analysis_results" / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    training_history = []
    if not args.skip_training:
        training_history = trainer.fit(
            data.trainloader,
            data.valloader,
            args.resume_epoch,
        )
        evaluate_at, training_history = trainer.load_for_evaluation()
        print("Training completed. Evaluating at epoch:", evaluate_at)
    else:
        print("Skipping training. Evaluating at epoch:", args.evaluate_at_epoch)
        evaluate_at, training_history = trainer.load_for_evaluation(
            args.evaluate_at_epoch
        )

    if args.compare_ca_predictions:
        if "gbif" not in data.test_loaders:
            raise ValueError("GBIF test loader was not created.")
        if not isinstance(trainer, ConsistencyAwareTrainer):
            raise TypeError("CA prediction comparison requires the CA trainer.")
        comparison = trainer.compare_prediction_modes(data.test_loaders["gbif"])
        metric_names = (
            "order_acc",
            "family_acc",
            "genus_acc",
            "species_acc",
            "fpa",
            "tice",
            "wap",
        )
        for mode, metrics in comparison.items():
            print(f"\nGBIF metrics using {mode} predictions (checkpoint epoch {evaluate_at})")
            for name in metric_names:
                print(f"{name:<12} {metrics[name].item():.4f}")
        return

    print("Evaluating on validation set")
    val_history = trainer.evaluate(data.valloader, evaluate_at)
    test_subset_histories = {}
    for name, loader in data.subset_test_loaders.items():
        print(f"Evaluating on shared-species subset: {name}")
        test_subset_histories[name] = trainer.evaluate(loader, evaluate_at)

    if args.analyze:
        print("\nRunning model analysis...")
        val_results = trainer.analyze(data.valloader)
        trainer.save_analysis(val_results, data.mappings, output_dir, "val")
        for dataset_key, loader in data.test_loaders.items():
            results = trainer.analyze(loader)
            trainer.save_analysis(
                results,
                data.mappings,
                output_dir,
                f"{dataset_key}_test",
            )

    test_histories = {}
    for dataset_key, loader in data.test_loaders.items():
        print(f"Evaluating on test set: {dataset_key}")
        test_histories[dataset_key] = trainer.evaluate(loader, evaluate_at)
    trainer.save_evaluation_histories(
        val_history,
        training_history,
        evaluate_at,
        output_dir,
        test_histories=test_histories,
        test_subset_histories=test_subset_histories,
    )
