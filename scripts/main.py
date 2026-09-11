import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data_processing.datasets import CropAndWeed
from data_processing.preparation import CropAndWeedPreparationStrategy
from torch.utils.data import DataLoader
from pathlib import Path
import os
import pandas as pd
from config import HIERARCHY_PATH, BBOX_DIR_PATH, IMAGE_DIR_PATH

#print(image_dir_path_sofie)
# creates a prepared_data.csv file 
strategy = CropAndWeedPreparationStrategy(bbox_dir_path=BBOX_DIR_PATH, image_dir_path=IMAGE_DIR_PATH, hierarchy_path=str(HIERARCHY_PATH))
dataset = CropAndWeed(strategy=strategy)

#dataloader = DataLoader(dataset, batch_size=16 ,shuffle=True)
# for entry in dataset:
#     image, hierarchy, bbox, filename = entry
#     print(os.path.basename(filename), hierarchy, bbox)



