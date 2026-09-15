import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data_processing.datasets import CropAndWeed, Bjerge
from data_processing.preparation import CropAndWeedPreparationStrategy, BjergePreparationStrategy
from torch.utils.data import DataLoader
from pathlib import Path
import os
import pandas as pd
from config import IMAGE_DIR_PATH_BJERGE, HIERARCHY_PATH_BJERGE

#from config import IMAGE_DIR_PATH_CNW, BBOX_DIR_PATH_CNW, HIERARCHY_PATH_CNW


# # creates a prepared_data.csv file for the Bjerge2023
#strategy = BjergePreparationStrategy(image_dir_path=IMAGE_DIR_PATH_BJERGE, hierarchy_path=str(HIERARCHY_PATH_BJERGE))
#dataset = Bjerge(strategy=strategy)



# drive_path = Path(
#     IMAGE_DIR_PATH_BJERGE
# )
# print("Google Drive path:", drive_path)

# print("Exists:", drive_path.exists())
# print("Is directory:", drive_path.is_dir())

# if drive_path.exists():
#     print("Google Drive is mounted and accessible")
# else:
#     print("Google Drive path is not accessible")

#path = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/Bjerge2023/hierarchicalTrain (Unzipped Files)/trainNIGBIF"
#path = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/Bjerge2023/hierarchicalTrain (Unzipped Files)/trainNIGBIF/Coleoptera Coccinellidae Coccinella septempunctata"
path = "/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset/Bjerge2023/hierarchicalTrain (Unzipped Files)/trainNIGBIF/Hymenoptera Apidae Bombus lapidarius"
directory = Path(path)

for file in directory.iterdir():
    print(file.name)