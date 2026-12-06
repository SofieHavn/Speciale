sbatch Speciale/hendrix/test_tables_insects.sh
DATASET_KEY=ip102_resize_test sbatch Speciale/hendrix/confusion_matrix.sh
DATASET_KEY=ip102_pad_test sbatch Speciale/hendrix/confusion_matrix.sh
DATASET_KEY=ip102_discard_test sbatch Speciale/hendrix/confusion_matrix.sh
TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=gbif_test sbatch hendrix/support_correlation.sh insects
TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=bjerge_pad_test LABEL_SPECIES_FILE=data/bjerge_species_labels.txt sbatch hendrix/support_correlation.sh insects
TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=bjerge_resize_test LABEL_SPECIES_FILE=data/bjerge_species_labels.txt sbatch hendrix/support_correlation.sh insects
TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=ip102_pad_test LABEL_SPECIES_FILE=data/ip102_species_labels.txt sbatch hendrix/support_correlation.sh insects
TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=ip102_resize_test LABEL_SPECIES_FILE=data/ip102_species_labels.txt sbatch hendrix/support_correlation.sh insects
TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=ip102_discard_test LABEL_SPECIES_FILE=data/ip102_species_labels.txt sbatch hendrix/support_correlation.sh insects