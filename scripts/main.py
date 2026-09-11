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


# creates a prepared_data.csv file for the CropAndWeed dataset
#strategy = CropAndWeedPreparationStrategy(bbox_dir_path=BBOX_DIR_PATH, image_dir_path=IMAGE_DIR_PATH, hierarchy_path=str(HIERARCHY_PATH))
#dataset = CropAndWeed(strategy=strategy)

#dataloader = DataLoader(dataset, batch_size=16 ,shuffle=True)
# for entry in dataset:
#     image, hierarchy, bbox, filename = entry
#     print(os.path.basename(filename), hierarchy, bbox)

# creates a prepared_data.csv file for the Bjerge2023
strategy = BjergePreparationStrategy(image_dir_path=IMAGE_DIR_PATH_BJERGE, 
                                          hierarchy_path=str(HIERARCHY_PATH_BJERGE))
dataset = Bjerge(strategy=strategy)


