sbatch Speciale/hendrix/plant_taxonomy_tree.sh plot
sbatch Speciale/hendrix/generate_loss_plots_plants.sh
# confusion matrix with top5 and not top5 option
TOP5_ONLY=1 DATASET_KEY=gbif_test sbatch Speciale/hendrix/confusion_matrix.sh plants
TOP5_ONLY=0 DATASET_KEY=gbif_test sbatch Speciale/hendrix/confusion_matrix.sh plants


DATASET_KEY=cnw_resize_test sbatch Speciale/hendrix/confusion_matrix.sh plants
DATASET_KEY=cnw_pad_test sbatch Speciale/hendrix/confusion_matrix.sh plants
DATASET_KEY=cnw_discard_test sbatch Speciale/hendrix/confusion_matrix.sh plants

# unseen
SPECIES_FILE=/home/gdx888/Speciale/data/cnw_species_not_in_gbif.txt \
DATASET_KEY=cnw_pad_test sbatch Speciale/hendrix/plot_unseen.sh plants

SPECIES_FILE=/home/gdx888/Speciale/data/cnw_species_not_in_gbif.txt \
DATASET_KEY=cnw_resize_test sbatch Speciale/hendrix/plot_unseen.sh plants

SPECIES_FILE=/home/gdx888/Speciale/data/cnw_species_not_in_gbif.txt \
DATASET_KEY=cnw_discard_test sbatch Speciale/hendrix/plot_unseen.sh plants



#sbatch Speciale/hendrix/test_tables_plants.sh

#DATASET_KEY=cnw_resize_test sbatch Speciale/hendrix/confusion_matrix.sh plants
#DATASET_KEY=cnw_pad_test sbatch Speciale/hendrix/confusion_matrix.sh plants
#DATASET_KEY=cnw_discard_test sbatch Speciale/hendrix/confusion_matrix.sh plants

#LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=gbif_test sbatch Speciale/hendrix/support_correlation.sh plants
#TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=cnw_pad_test LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt sbatch Speciale/hendrix/support_correlation.sh plants
#TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=cnw_resize_test LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt sbatch Speciale/hendrix/support_correlation.sh plants
#TRAIN_CSV=/home/gdx888/plants/train_moved.csv DATASET_KEY=cnw_discard_test LABEL_SPECIES_FILE=/home/gdx888/Speciale/data/plants_chosen.txt sbatch Speciale/hendrix/support_correlation.sh plants

#sbatch Speciale/hendrix/symmetry.sh plants