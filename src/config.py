from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent  

## External GBIF data path (sofie local)
#EXTERNAL_GBIF = "Speciale/data/gbif/"
#EXTERNAL_GBIF = "/Users/sofiehavn/Desktop/Speciale/data/gbif/"

HENDRIX_USERS = {
    "plants": "gdx888",
    "insects": "wzp568",
}

LOCAL_USER_PATHS = {
    "plants": "/Users/sofiehavn/Desktop/hendrix/plants",
    "insects": "/Users/linneaandersen/Dev/Speciale/speciale/data/gbif/insects"
} 


# Linnea ekstern drev
#EXTERNAL_GBIF = "/Volumes/Ekstern/Speciale/data/gbif/"

GBIF_DATA_DIR = PROJECT_ROOT / "data" / "gbif"

#IMAGE_DIR_PATH = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/images"
#BBOX_DIR_PATH_SOFIE = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/CropAndWeed/data/bboxes/Scientific"

IMAGE_DIR_PATH_CNW = "/home/gdx888/cnw2"
BBOX_DIR_PATH_CNW = "/home/gdx888/cnw/bboxes/Scientific"

HIERARCHY_PATH_CNW = "/home/gdx888/Speciale/data/cnw/cnw_hierarchy_label_crop_or_weed.csv"

PREPARED_DATA_NAME_CNW = "/home/gdx888/plants/prepared_data_cnw.csv"



## for bjerge data 
IMAGE_DIR_PATH_BJERGE = "/Users/sofiehavn/Downloads/hierarchicalTest/testNI"
HIERARCHY_PATH_BJERGE = PROJECT_ROOT / "data" / "cnw_hierarchy_label.csv"



## for IP102 data
split = "test"
user = "linneaandersen"
IMAGE_DIR_PATH_IP102 = "/Users/" + user + "/Downloads/IP102/classification/" + split
HIERARCHY_PATH_IP102 = PROJECT_ROOT / "data" / "IP102_hierarchy_all_matches.csv"
#PREPARED_DATA_NAME_IP102 = "IP102_prepared_" + split + ".csv"

# Linnea ekstern drev
EXTERNAL_DRIVE = "/Volumes/Ekstern/Speciale/data/"
EXTERNAL_DIR = "/home/wzp568/"
EXTERNAL_GBIF = "/Users/linneaandersen/Dev/speciale/Speciale/data/gbif"
PREPARED_DATA_NAME_BJERGE = EXTERNAL_DIR + "bjerge/prepared_data_bjerge_ni_test.csv"
PREPARED_DATA_NAME_IP102 = EXTERNAL_DIR + "ip102/" + "IP102_prepared_" + split + ".csv"
BJERGE_DATA = EXTERNAL_DRIVE + "bjerge/hierarchicalTest/testNI/"

# Color palette
COLOR_PALETTE = {

    # green
    "plants": {
        "light": "#CAD593",
        "mid": "#5B804F",
        "dark": "#2A3C24",
        "accent": "#006B3C",
        "complementary": "#744B80",
    },
    "insects": {
        "light": "#FFD085",
        "mid": "#E5953A",
        "dark": "#BA5A1E",
        "accent": "#A63D00",
        "complementary": "#2E659B",
    },
    "eval": {
        "correct": "#27CE6D",
        "incorrect": "#D50000",
        "muted_correct": "#7FAF8A",
        "muted_incorrect": "#C98282",
    },
    
    "teal": {
        "light": "#ABDDC9",
        "mid": "#5DA6A2",
        "dark": "#156064",
    },

    "blue" : { 
        "light": "#C1EEFF",
        "mid": "#6F9CEB",
        "dark": "#2B3A67",
    },

    "pink": {
        "light": "#DDC3D0",
        "mid": "#AA4465",
        "dark": "#550527",
    },

    "brown": {
        "light": "#DAA588",
        "mid": "#804E35",
        "dark": "#493126"
    },
    #"dark_plum": "#31081F",
}

