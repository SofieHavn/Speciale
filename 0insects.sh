sbatch Speciale/hendrix/species_bar_plots_insects.sh

sbatch Speciale/hendrix/insect_taxonomy_tree.sh plot
sbatch Speciale/hendrix/generate_loss_plots_insects.sh
# confusion matrix with top5 and not top5 option
TOP5_ONLY=1 DATASET_KEY=gbif_test sbatch Speciale/hendrix/confusion_matrix.sh insects
TOP5_ONLY=0 DATASET_KEY=gbif_test sbatch Speciale/hendrix/confusion_matrix.sh insects

DATASET_KEY=ip102_resize_test sbatch Speciale/hendrix/confusion_matrix.sh insects 
DATASET_KEY=ip102_pad_test sbatch Speciale/hendrix/confusion_matrix.sh insects
DATASET_KEY=ip102_discard_test sbatch Speciale/hendrix/confusion_matrix.sh insects 
DATASET_KEY=bjerge_resize_test sbatch Speciale/hendrix/confusion_matrix.sh insects
DATASET_KEY=bjerge_pad_test sbatch Speciale/hendrix/confusion_matrix.sh insects

# heatmap unseen
SPECIES_FILE=/home/wzp568/Speciale/data/ip102_species_not_in_gbif.txt \
DATASET_KEY=ip102_discard_test sbatch Speciale/hendrix/plot_unseen.sh insects

SPECIES_FILE=/home/wzp568/Speciale/data/ip102_species_not_in_gbif.txt \
DATASET_KEY=ip102_pad_test sbatch Speciale/hendrix/plot_unseen.sh insects

SPECIES_FILE=/home/wzp568/Speciale/data/ip102_species_not_in_gbif.txt \
DATASET_KEY=ip102_resize_test sbatch Speciale/hendrix/plot_unseen.sh insects

# species predictions
DATASET_KEY=gbif_test sbatch Speciale/hendrix/circle_diagram.sh insects \
  "Xylocopa iris" "Xylocopa violacea"

DATASET_KEY=gbif_test sbatch Speciale/hendrix/circle_diagram.sh insects \
  "Phyllotreta undulata" "Phyllotreta vittula"

DATASET_KEY=gbif_test sbatch Speciale/hendrix/circle_diagram.sh insects \
  "Ceratina cyanea" "Ceratina cucurbitina"

DATASET_KEY=gbif_test sbatch Speciale/hendrix/circle_diagram.sh insects \
  "Eristalis abusivus" "Eristalis arbustorum"

DATASET_KEY=gbif_test sbatch Speciale/hendrix/circle_diagram.sh insects \
  "Anthopora retusa" "Plusia putnami"

DATASET_KEY=gbif_test sbatch Speciale/hendrix/circle_diagram.sh insects \
  "Meloe autumnalis" "Bombus schrenki"









#sbatch Speciale/hendrix/test_tables_insects.sh
#DATASET_KEY=ip102_resize_test sbatch Speciale/hendrix/confusion_matrix.sh insects
#DATASET_KEY=ip102_pad_test sbatch Speciale/hendrix/confusion_matrix.sh insects
#DATASET_KEY=ip102_discard_test sbatch Speciale/hendrix/confusion_matrix.sh insects 
#LABEL_SPECIES_FILE=/home/wzp568/Speciale/data/insects_chosen.txt TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=gbif_test sbatch Speciale/hendrix/support_correlation.sh insects
#TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=bjerge_pad_test LABEL_SPECIES_FILE=/home/wzp568/Speciale/data/bjerge_species_labels.txt sbatch Speciale/hendrix/support_correlation.sh insects
#TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=bjerge_resize_test LABEL_SPECIES_FILE=/home/wzp568/Speciale/data/bjerge_species_labels.txt sbatch Speciale/hendrix/support_correlation.sh insects
#TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=ip102_pad_test LABEL_SPECIES_FILE=/home/wzp568/Speciale/data/ip102_species_labels.txt sbatch Speciale/hendrix/support_correlation.sh insects
#TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=ip102_resize_test LABEL_SPECIES_FILE=/home/wzp568/Speciale/data/ip102_species_labels.txt sbatch Speciale/hendrix/support_correlation.sh insects
#TRAIN_CSV=/home/wzp568/insects/train_moved.csv DATASET_KEY=ip102_discard_test LABEL_SPECIES_FILE=/home/wzp568/Speciale/data/ip102_species_labels.txt sbatch Speciale/hendrix/support_correlation.sh insects