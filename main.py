
from data.datasets import CropAndWeed
from data.preparation import CropAndWeedPreparationStrategy
from torch.utils.data import DataLoader


bbox_dir_path = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/bboxes/Scientific"
image_dir_path = "/Users/linneaandersen/Dev/speciale/cropandweed-dataset/data/images"
hierarchy_path = ""

strategy = CropAndWeedPreparationStrategy()
dataset = CropAndWeed(bbox_dir_path=bbox_dir_path, image_dir_path=image_dir_path, hierarchy_path=hierarchy_path, strategy=strategy)

#dataloader = DataLoader(dataset, batch_size=16 ,shuffle=True)
image, hierarchy, bbox = dataset[0]
print(image.size, hierarchy, bbox)  
