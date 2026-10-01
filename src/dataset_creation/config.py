from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent  

#IMAGE_DIR_PATH = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/images"
#BBOX_DIR_PATH_SOFIE = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/bboxes/Scientific"

IMAGE_DIR_PATH_CNW = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/images"
BBOX_DIR_PATH_CNW = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/bboxes/Scientific"

HIERARCHY_PATH_CNW = PROJECT_ROOT / "data" / "cnw_hierarchy_label.csv"

PREPARED_DATA_NAME_CNW = PROJECT_ROOT / "data" / "prepared_data_cnw.csv"


## for bjerge data 
IMAGE_DIR_PATH_BJERGE = "/Users/sofiehavn/Downloads/hierarchicalTest/testNI"
HIERARCHY_PATH_BJERGE = PROJECT_ROOT / "data" / "cnw_hierarchy_label.csv"
PREPARED_DATA_NAME_BJERGE = "prepared_data_bjerge_ni_test.csv"


## for IP102 data
split = "train"
user = "linneaandersen"
IMAGE_DIR_PATH_IP102 = "/Users/" + user + "/Downloads/IP102/classification/" + split
HIERARCHY_PATH_IP102 = PROJECT_ROOT / "data" / "IP102_hierarchy_all_matches.csv"
PREPARED_DATA_NAME_IP102 = "IP102_prepared_" + split + ".csv"

# Linnea ekstern drev
EXTERNAL_GBIF = "/Volumes/Ekstern/Speciale/data/gbif/"

# Color palette
COLOR_PALETTE = {

    # green
    "plants": {
        "light": "#CAD593",
        "mid": "#5B804F",
        "dark": "#2A3C24",
    },

    # orange
    "insects": {
        "light": "#FFD085",
        "mid": "#E5953A",
        "dark": "#BA5A1E",
    },
    
    "teal": {
        "light_teal": "#ABDDC9",
        "mid_mint": "#5DA6A2",
        "dark_teal": "#156064",
    },

    "blue" : { 
        "light_blue": "#C1EEFF",
        "mid_blue": "#6F9CEB",
        "dark_blue": "#2B3A67",
    },

    "pink": {
        "light_pink": "#DDC3D0",
        "mid_pink": "#AA4465",
        "dark_pink": "#550527",
    },

    "brown": {
        "light_brown": "#DAA588",
        "mid_brown": "#804E35",
        "dark_brown": "#493126"
    },
    #"dark_plum": "#31081F",
}