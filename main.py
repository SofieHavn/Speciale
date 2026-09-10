
from data_processing.datasets import CropAndWeed
from data_processing.preparation import CropAndWeedPreparationStrategy
from torch.utils.data import DataLoader
from pathlib import Path
import os

bbox_dir_path_sofie = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/bboxes/Scientific"
image_dir_path_sofie = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/images"

PROJECT_ROOT = Path(__file__).resolve().parent  
BBOX_DIR = PROJECT_ROOT / "dataset" / "CropAndWeed" / "data" / "bboxes" /"Scientific"
hierarchy_path = PROJECT_ROOT / "data" / "cnw_hierarchy_label.csv"

# possible_paths = [
#     Path("/Users/linneaandersen/Library/CloudStorage/GoogleDrive-linneasandersen@gmail.com/Mit drev/DALAS/data"), # Modern
#     Path("/Users/linneaandersen/Google Drive/Mit drev/DALAS/data"), # Legacy
#     Path.home() / "Google Drive" / "Mit drev" / "DALAS" / "data" # Dynamic Home
# ]



# GOOGLE_DRIVE = next((p for p in possible_paths if p.exists()), None)
# GOOGLE_DRIVE_EN = Path("/Users/linneaandersen/Google Drive/My Drive/DALAS/data")

bbox_dir_path_linnea = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/bboxes/Scientific"
image_dir_path_linnea = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/images"

print(image_dir_path_sofie)
strategy = CropAndWeedPreparationStrategy(bbox_dir_path=bbox_dir_path_sofie, image_dir_path=image_dir_path_sofie, hierarchy_path=hierarchy_path)
dataset = CropAndWeed(strategy=strategy)

#dataloader = DataLoader(dataset, batch_size=16 ,shuffle=True)
for entry in dataset:
    image, hierarchy, bbox, filename = entry
    print(os.path.basename(filename), hierarchy, bbox)




