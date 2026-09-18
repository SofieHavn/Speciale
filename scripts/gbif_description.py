import pandas as pd
import matplotlib.pyplot as plt
import time
from tqdm import tqdm

domain = 'plants'

#species_counts_file_path = '../data/gbif/plants/occurrences/species_counts.csv'
#file_path = '../data/gbif/plants/occurrences/occurrence.txt'
file_path = '../data/gbif/'+ domain + '/occurrences/occurrence.txt'
counts_file_path = '../data/gbif/'+ domain + '/occurrences/counts.csv'
PLOTS_ROOT = '../plots/'

counts = pd.read_csv(counts_file_path)
species_counts_data = counts['species_count']
genus_counts_data = counts.drop_duplicates('genus')['genus_count']
family_counts_data = counts.drop_duplicates('family')['family_count']
missing_genus =  counts['genus'].isna()
missing_species = counts['species'].isna()
genus_counts_no_species = counts[missing_species]['genus_count']
family_counts_no_species = counts[missing_species]['family_count']

print("Number of species:", len(counts))
print("Smallest class (species):", species_counts_data.idxmin(), species_counts_data.min())
print("Largest class (species) :", species_counts_data.idxmax(), species_counts_data.max())
print("Mean samples per species:", species_counts_data.mean())
print("Std dev samples per species:", species_counts_data.std())
print("Median samples per species:", species_counts_data.median())
print("Species nans:", counts['species'].isna().sum())
print("Genus nans:", counts['genus'].isna().sum())
print("Family nans:", counts['family'].isna().sum())

number_of_scientific_names = len(counts)
number_of_species = number_of_scientific_names - counts['species'].isna().sum()
number_of_genera = number_of_scientific_names - number_of_species - counts['genus'].isna().sum()
number_of_families = number_of_scientific_names - number_of_genera - number_of_species

print("Number of species: ", number_of_species)
print("Number of genera: ", number_of_genera)
print("Number of families: ", number_of_families)
print("Sum: ", number_of_species + number_of_families + number_of_genera)

bins = [0, 1, 10, 100, 1000, 10000, 50000, 100000, float('inf')]
labels = ['1', '2-10', '11-100', '101-1k', '1k-10k', '10k-50k', '50k-100k', '100k+']

def plot_occurrences_bars(counts_data,bins, labels, figure_name, domain, level='species'):
    binned_data = pd.cut(counts_data, bins=bins, labels=labels)
    counts = binned_data.value_counts().reindex(labels)

    plt.figure(figsize=(10, 6))
    bars = plt.bar(counts.index, counts.values, color='#4C72B0', edgecolor='black')

    for bar in bars:
        yval = bar.get_height()
        if pd.notna(yval) and yval > 0:
            # Multiply by 1.1 on a log scale to place the text slightly above the bar
            plt.text(bar.get_x() + bar.get_width()/2, yval, int(yval), ha='center', va='bottom')

    plt.title(domain.capitalize() + ': Number of ' + level + ' by sample count range', fontsize=14, pad=15)
    plt.xlabel('Number of samples per ' + level, fontsize=12)
    plt.ylabel('Count of ' + level, fontsize=12)

    # Use a log scale so massively different ranges can be seen on the same chart
    #plt.yscale('log')
    #plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()

    plt.savefig(figure_name)

plot_occurrences_bars(species_counts_data, bins, labels, PLOTS_ROOT +  domain + '_barplots_species.png', domain)
plot_occurrences_bars(genus_counts_data, bins, labels, PLOTS_ROOT + domain + '_barplots_genus.png', domain, 'genus')
plot_occurrences_bars(family_counts_data, bins, labels, PLOTS_ROOT + domain + '_barplots_family.png', domain, 'family')