from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent  

#IMAGE_DIR_PATH = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/images"
#BBOX_DIR_PATH_SOFIE = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/bboxes/Scientific"

IMAGE_DIR_PATH_CNW = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/images"
BBOX_DIR_PATH_CNW = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/bboxes/Scientific"

HIERARCHY_PATH_CNW = PROJECT_ROOT / "data" / "cnw_hierarchy_label.csv"

PREPARED_DATA_NAME_CNW = PROJECT_ROOT / "data" / "prepared_data_cnw.csv"


## for bjerge data 
IMAGE_DIR_PATH_BJERGE = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/Bjerge2023/hierarchicalTrain (Unzipped Files)/trainNI"
HIERARCHY_PATH_BJERGE = PROJECT_ROOT / "data" / "cnw_hierarchy_label.csv"
PREPARED_DATA_NAME_BJERGE = "prepared_data_bjerge_ni.csv"


## for IP102 data
split = "train"
user = "linneaandersen"
IMAGE_DIR_PATH_IP102 = "/Users/" + user + "/Downloads/IP102/classification/" + split
HIERARCHY_PATH_IP102 = PROJECT_ROOT / "data" / "IP102_hierarchy_all_matches.csv"
PREPARED_DATA_NAME_IP102 = "IP102_prepared_" + split + ".csv"

