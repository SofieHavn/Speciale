sbatch Speciale/hendrix/test_tables_plants.sh

DATASET_KEY=cnw_resize_test sbatch Speciale/hendrix/confusion_matrix.sh plants
DATASET_KEY=cnw_pad_test sbatch Speciale/hendrix/confusion_matrix.sh plants
DATASET_KEY=cnw_discard_test sbatch Speciale/hendrix/confusion_matrix.sh plants

LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=gbif_test sbatch Speciale/hendrix/support_correlation.sh plants
TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=cnw_pad_test LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt sbatch Speciale/hendrix/support_correlation.sh plants
TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=cnw_resize_test LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt sbatch Speciale/hendrix/support_correlation.sh plants
TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=cnw_discard_test LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt sbatch Speciale/hendrix/support_correlation.sh plants

sbatch Speciale/hendrix/symmetry.sh plants