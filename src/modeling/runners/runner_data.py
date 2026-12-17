from dataclasses import dataclass
from pathlib import Path
import random
import pandas as pd
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Subset
from torch.utils.data._utils.collate import default_collate

from config import HENDRIX_USERS, LOCAL_USER_PATHS
from modeling.data_processing.datasets import (
    Bjerge,
    CropAndWeed,
    GBIF,
    HierarchicalTrainingDataset,
    IP102,
)
from modeling.data_processing.image_transforms import evaluation_geometry
from modeling.data_processing.preparation import (
    BjergePreparationStrategy,
    CropAndWeedPreparationStrategy,
    GBIFPreparationStrategy,
    IP102PreparationStrategy,
)
from modeling.utils import (
    filter_to_shared_classes,
    filter_unseen_species,
    validate_train_val_data,
)


@dataclass
class RunnerData:
    trainloader: DataLoader
    valloader: DataLoader
    mappings: dict
    class_counts: dict
    prediction_tree: list
    hierarchy_matrices: tuple | None
    sample_counts: list | None
    test_loaders: dict[str, DataLoader]
    subset_test_loaders: dict[str, DataLoader]
    subset_test_sizes: dict[str, int]
    train_size: int
    val_size: int
    test_sizes: dict[str, int]


_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)

class SimulateRealWorldLowRes:
    def __call__(self, img):
        # Triggered uniquely for every single image
        target_size = random.randrange(60, 101, 4)
        img = TF.resize(img, [target_size, target_size])
        img = TF.resize(img, [224, 224])
        return img

def _image_transforms(low_res_prob=0.0):
    training_steps = [
        transforms.Resize(224),
        transforms.RandomCrop(224, padding=4),
    ]
    if low_res_prob > 0.0:
        training_steps.append(transforms.RandomApply([SimulateRealWorldLowRes()], p=low_res_prob))

    training_steps.extend(
        [
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )
    training_transform = transforms.Compose(training_steps)
    evaluation_transform = transforms.Compose(
        [
            *evaluation_geometry(),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )
    return training_transform, evaluation_transform
def collate_fn(batch):
    images, targets, metadata = zip(*batch)

    return (
        default_collate(images),
        default_collate(targets),
        list(metadata),
    )


def _make_loader(dataset, mappings, transform, batch_size, num_workers, shuffle=False):
    hierarchical_dataset = HierarchicalTrainingDataset(
        dataset,
        mappings,
        transform=transform,
    )
    return DataLoader(
        hierarchical_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=shuffle,
        collate_fn=collate_fn,

    )


def _row_keys(dataset):
    dataframe = dataset.strategy.df.reset_index(drop=True)
    key_columns = ["image_path"]
    if "bbox_number" in dataframe.columns:
        key_columns.append("bbox_number")
    return key_columns, [
        tuple(row[column] for column in key_columns)
        for _, row in dataframe.iterrows()
    ]


def _variant_indices(dataset, key_columns, valid_keys):
    dataframe = dataset.strategy.df.reset_index(drop=True)
    return [
        row_index
        for row_index, row in dataframe.iterrows()
        if tuple(row[column] for column in key_columns) in valid_keys
    ]


def _dataset_paths(domain, external_dir):
    if domain == "insects":
        return {
            "bjerge_images": external_dir / "bjerge" / "testNI",
            "bjerge_hierarchy": external_dir / "bjerge" / "bjerge2023_hierarchy_label.csv",
            "ip102_images": external_dir / "ip102" / "test",
            "ip102_hierarchy": external_dir / "ip102" / "IP102_hierarchy_all_matches.csv",
        }
    return {
        "cnw_images": Path("/home/gdx888/cnw2"),
        "cnw_bboxes": Path("/home/gdx888/cnw/bboxes/Scientific"),
        "cnw_hierarchy": Path(
            "/home/gdx888/Speciale/data/cnw/cnw_hierarchy_label_crop_or_weed.csv"
        ),
    }


def _build_test_datasets(
    domain,
    paths,
    mappings,
    test_image_dir,
    hierarchy_path,
    test_data_path,
    data_dir,
    batch_size,
    num_workers,
    evaluation_transform,
    gbif_only=False,
    persist_cnw_artifacts=True,
):
    raw_datasets = {}
    test_loaders = {}
    test_sizes = {}

    def add_variant(key, dataset, indices=None):
        selected_dataset = Subset(dataset, indices) if indices is not None else dataset
        loader = _make_loader(
            selected_dataset,
            mappings,
            evaluation_transform,
            batch_size,
            num_workers,
        )
        test_loaders[key] = loader
        test_sizes[key] = (
            len(indices) if indices is not None else len(dataset.strategy.df)
        )

    if not gbif_only and domain == "insects":
        bjerge_strategy = BjergePreparationStrategy(
            str(paths["bjerge_images"]),
            str(paths["bjerge_hierarchy"]),
        )
        bjerge_dataset = Bjerge(bjerge_strategy)
        raw_datasets["bjerge"] = bjerge_dataset
        bjerge_indices = filter_unseen_species(
            bjerge_dataset,
            mappings,
            "Bjerge",
        )
        bjerge_key_columns, bjerge_keys = _row_keys(bjerge_dataset)
        bjerge_valid_keys = {bjerge_keys[index] for index in bjerge_indices}
        add_variant("bjerge_pad", bjerge_dataset, bjerge_indices)

        bjerge_resize = Bjerge(
            BjergePreparationStrategy(
                str(paths["bjerge_images"]),
                str(paths["bjerge_hierarchy"]),
                transform_strategy="resize_and_crop",
            )
        )
        add_variant(
            "bjerge_resize",
            bjerge_resize,
            _variant_indices(bjerge_resize, bjerge_key_columns, bjerge_valid_keys),
        )

        ip102_dataset = IP102(
            IP102PreparationStrategy(
                str(paths["ip102_images"]),
                str(paths["ip102_hierarchy"]),
            )
        )
        raw_datasets["ip102"] = ip102_dataset
        ip102_indices = filter_unseen_species(ip102_dataset, mappings, "IP102")
        ip102_key_columns, ip102_keys = _row_keys(ip102_dataset)
        ip102_valid_keys = {ip102_keys[index] for index in ip102_indices}
        add_variant("ip102_pad", ip102_dataset, ip102_indices)

        for variant, strategy_name in (
            ("ip102_resize", "resize_and_crop"),
            ("ip102_discard", "discard"),
        ):
            dataset = IP102(
                IP102PreparationStrategy(
                    str(paths["ip102_images"]),
                    str(paths["ip102_hierarchy"]),
                    transform_strategy=strategy_name,
                )
            )
            add_variant(
                variant,
                dataset,
                _variant_indices(dataset, ip102_key_columns, ip102_valid_keys),
            )
    elif not gbif_only:
        cnw_dataset = CropAndWeed(
            CropAndWeedPreparationStrategy(
                str(paths["cnw_bboxes"]),
                str(paths["cnw_images"]),
                str(paths["cnw_hierarchy"]),
                save_prepared_data=persist_cnw_artifacts,
            )
        )
        raw_datasets["cnw"] = cnw_dataset
        cnw_cache = data_dir / "cnw_valid_idx.csv"
        if cnw_cache.is_file():
            cnw_indices = pd.read_csv(cnw_cache).iloc[:, -1].tolist()
        else:
            cnw_indices = filter_unseen_species(cnw_dataset, mappings, "cnw")
            if persist_cnw_artifacts:
                pd.DataFrame(cnw_indices).to_csv(cnw_cache)
        cnw_key_columns, cnw_keys = _row_keys(cnw_dataset)
        cnw_valid_keys = {cnw_keys[index] for index in cnw_indices}
        add_variant("cnw_pad", cnw_dataset, cnw_indices)

        for variant, strategy_name in (
            ("cnw_resize", "resize_and_crop"),
            ("cnw_discard", "discard"),
        ):
            dataset = CropAndWeed(
                CropAndWeedPreparationStrategy(
                    str(paths["cnw_bboxes"]),
                    str(paths["cnw_images"]),
                    str(paths["cnw_hierarchy"]),
                    transform_strategy=strategy_name,
                    save_prepared_data=persist_cnw_artifacts,
                )
            )
            add_variant(
                variant,
                dataset,
                _variant_indices(dataset, cnw_key_columns, cnw_valid_keys),
            )

    gbif_strategy = GBIFPreparationStrategy(
        image_dir_path=str(test_image_dir),
        hierarchy_path=str(hierarchy_path),
        prepared_data_path=str(test_data_path),
    )
    gbif_dataset = GBIF(gbif_strategy)
    raw_datasets["gbif"] = gbif_dataset
    gbif_hierarchical_dataset = HierarchicalTrainingDataset(
        gbif_dataset,
        mappings,
        transform=evaluation_transform,
    )
    gbif_loader = DataLoader(
        gbif_hierarchical_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
        collate_fn=collate_fn
    )
    test_loaders["gbif"] = gbif_loader
    test_sizes["gbif"] = len(gbif_strategy.df)

    subset_test_loaders = {}
    subset_test_sizes = {}
    for domain_key, reference in raw_datasets.items():
        if domain_key == "gbif":
            continue
        subset_name = f"{domain_key}_species"
        indices = filter_to_shared_classes(
            gbif_dataset,
            reference,
            mappings,
            dataset_name=f"Test species represented in {domain_key}",
        )
        if not indices:
            raise ValueError(
                f"No test samples have species present in {domain_key}."
            )
        subset_test_loaders[subset_name] = DataLoader(
            Subset(gbif_hierarchical_dataset, indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            collate_fn=collate_fn
        )
        subset_test_sizes[subset_name] = len(indices)

    return test_loaders, subset_test_loaders, subset_test_sizes, test_sizes


def load_runner_data(args, include_ca_metadata=False):
    batch_size = 8 if args.environment == "local" else 64
    if args.environment == "local":
        data_dir = Path(LOCAL_USER_PATHS[args.domain])
        external_dir = Path("/Volumes/Ekstern/Speciale/data")
    else:
        data_dir = Path("/home") / HENDRIX_USERS[args.domain] / args.domain
        external_dir = Path("/home") / HENDRIX_USERS[args.domain]

    hierarchy_path = data_dir / "occurrences.csv"
    train_image_dir = data_dir / "split_images" / "train"
    val_image_dir = data_dir / "split_images" / "val"
    test_image_dir = data_dir / "split_images" / "test"
    train_data_path = data_dir / "train_moved.csv"
    val_data_path = data_dir / "val_moved.csv"
    test_data_path = data_dir / "test_moved.csv"
    tree_file_path = data_dir / "prediction_tree.json"
    paths = _dataset_paths(args.domain, external_dir)
    test_datasets = {}
    if args.test:
        if getattr(args, "compare_ca_predictions", False):
            test_datasets = {}
        elif args.domain == "insects":
            test_datasets = {
                "Bjerge": {
                    "image_dir": paths["bjerge_images"],
                    "hierarchy_path": paths["bjerge_hierarchy"],
                    "id_column": "scientific_label_id",
                },
                "IP102": {
                    "image_dir": paths["ip102_images"],
                    "hierarchy_path": paths["ip102_hierarchy"],
                    "id_column": "label_id",
                },
            }
        else:
            test_datasets = {
                "CNW": {
                    "image_dir": paths["cnw_images"],
                    "hierarchy_path": paths["cnw_hierarchy"],
                    "bboxes_path": paths["cnw_bboxes"],
                    "id_column": "scientific_label_id",
                },
            }
        test_datasets["GBIF"] = {
            "image_dir": test_image_dir,
            "hierarchy_path": hierarchy_path,
            "id_column": "gbifID",
        }

    validate_train_val_data(
        hierarchy_path,
        train_data_path,
        val_data_path,
        train_image_dir,
        val_image_dir,
        test_datasets=test_datasets,
    )

    training_transform, evaluation_transform = _image_transforms(
        low_res_prob=getattr(args, "low_res_prob", 0.0),
    )
    print(
        f"Low-res simulation probability: {getattr(args, 'low_res_prob', 0.0)}",
        flush=True,
    )
    train_strategy = GBIFPreparationStrategy(
        image_dir_path=str(train_image_dir),
        hierarchy_path=str(hierarchy_path),
        prepared_data_path=str(train_data_path),
    )
    train_dataset = GBIF(train_strategy)
    prediction_tree = train_strategy.get_prediction_tree(tree_file_path)
    hierarchy_matrices = None
    sample_counts = None
    if include_ca_metadata:
        hierarchy_matrices = train_strategy.get_parent_child_matrices(tree_file_path)
        sample_counts = train_strategy.get_sample_counts()

    val_strategy = GBIFPreparationStrategy(
        image_dir_path=str(val_image_dir),
        hierarchy_path=str(hierarchy_path),
        prepared_data_path=str(val_data_path),
    )
    val_dataset = GBIF(val_strategy)
    mappings = train_strategy.get_label_mappings()
    class_counts = train_strategy.get_class_counts()

    trainloader = _make_loader(
        train_dataset,
        mappings,
        training_transform,
        batch_size,
        args.num_workers,
        shuffle=True,
    )
    valloader = _make_loader(
        val_dataset,
        mappings,
        evaluation_transform,
        batch_size,
        args.num_workers,
    )

    test_loaders = {}
    subset_test_loaders = {}
    subset_test_sizes = {}
    test_sizes = {}
    if args.test:
        (
            test_loaders,
            subset_test_loaders,
            subset_test_sizes,
            test_sizes,
        ) = _build_test_datasets(
            args.domain,
            paths,
            mappings,
            test_image_dir,
            hierarchy_path,
            test_data_path,
            data_dir,
            batch_size,
            args.num_workers,
            evaluation_transform,
            gbif_only=getattr(args, "compare_ca_predictions", False),
        )

    return RunnerData(
        trainloader=trainloader,
        valloader=valloader,
        mappings=mappings,
        class_counts=class_counts,
        prediction_tree=prediction_tree,
        hierarchy_matrices=hierarchy_matrices,
        sample_counts=sample_counts,
        test_loaders=test_loaders,
        subset_test_loaders=subset_test_loaders,
        subset_test_sizes=subset_test_sizes,
        train_size=len(train_strategy.df),
        val_size=len(val_strategy.df),
        test_sizes=test_sizes,
    )