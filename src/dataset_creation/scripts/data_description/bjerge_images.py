import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.modeling.data_processing.datasets import CropAndWeed, Bjerge
from src.modeling.data_processing.preparation import CropAndWeedPreparationStrategy, BjergePreparationStrategy
from src.config import BJERGE_DATA, HIERARCHY_PATH_BJERGE, IMAGE_DIR_PATH_BJERGE

strategy = BjergePreparationStrategy(image_dir_path=IMAGE_DIR_PATH_BJERGE, 
                                          hierarchy_path=str(HIERARCHY_PATH_BJERGE))
dataset = Bjerge(strategy=strategy)

dataset.describe_data()

