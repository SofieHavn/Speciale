from pathlib import Path

#IMAGE_DIR_PATH = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/images"
IMAGE_DIR_PATH = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/images"

BBOX_DIR_PATH = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/bboxes/ScientificEval"
#BBOX_DIR_PATH_SOFIE = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/bboxes/Scientific"

PROJECT_ROOT = Path(__file__).resolve().parent  
HIERARCHY_PATH = PROJECT_ROOT / "data" / "cnw_hierarchy_label.csv"

PREPARED_DATA_NAME = "prepared_data.csv"