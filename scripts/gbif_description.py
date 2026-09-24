import pandas as pd
import matplotlib.pyplot as plt
import time
from tqdm import tqdm

domain = 'insects'

FLAG = 'DK'
#species_counts_file_path = '../data/gbif/plants/occurrences/species_counts.csv'
#file_path = '../data/gbif/plants/occurrences/occurrence.txt'
file_path = '../data/gbif/'+ domain + '/occurrences/occurrence.txt'
counts_file_path = '../data/gbif/'+ domain + '/occurrences/counts' + FLAG + 'test.csv'
PLOTS_ROOT = '../plots/'

counts = pd.read_csv(counts_file_path)
species_counts_data = counts[['species', 'species_count']]
genus_counts_data = counts.drop_duplicates('genus')[['genus', 'genus_count']]
family_counts_data = counts.drop_duplicates('family')[['family', 'family_count']]

species_counts_data = species_counts_data[ species_counts_data["species_count"] < 2]
species_counts_data = genus_counts_data[ genus_counts_data["genus_count"] < 2]
family_counts_data = family_counts_data[family_counts_data["family_count"] < 2]


# number of genus where species is null
num_genera_without_species = counts.loc[
    counts['species'].isna(), 'genus'
].nunique()

print("Number of genera without species: ", num_genera_without_species)

genera_without_species = counts.loc[
    counts['species'].isna(), 'genus'
].dropna().unique()

print("Genera without species: ", genera_without_species)

# number of families where species AND genus is null
num_families_without_species_genus = counts.loc[
    counts['species'].isna() & counts['genus'].isna(),
    'family'
].nunique()

print("Number of families without genera/species: ", num_families_without_species_genus)

families_without_species_genus = counts.loc[
    counts['species'].isna() & counts['genus'].isna(),
    'family'
].dropna().unique()

print("Families without genera/species: ",families_without_species_genus)


species_counts_data.to_csv("species_counts_data.csv")
genus_counts_data.to_csv("genus_counts_data.csv")
family_counts_data.to_csv("family_counts_data.csv")

print("Number of species total: ", len(species_counts_data))
print("Number of genera total: ", len(genus_counts_data))
print("Number of families total: ", len(family_counts_data))
 
missing_genus =  counts['genus'].isna()
missing_species = counts['species'].isna()
genus_counts_no_species = counts[missing_species]['genus_count']
family_counts_no_species = counts[missing_species]['family_count']




# print("Smallest class (species):", species_counts_data['species_count'].idxmin(), species_counts_data['species_count'].min())
# print("Largest class (species) :", species_counts_data['species_count'].idxmax(), species_counts_data['species_count'].max())
# print("Mean samples per species:", species_counts_data['species_count'].mean())
# print("Std dev samples per species:", species_counts_data['species_count'].std())
# print("Median samples per species:", species_counts_data['species_count'].median())
print("Species nans:", counts['species'].isna().sum())
print("Genus nans:", counts['genus'].isna().sum())
print("Family nans:", counts['family'].isna().sum())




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

# plot_occurrences_bars(species_counts_data['species_count'], bins, labels, PLOTS_ROOT +  domain + '_barplots_species.png', domain)
# plot_occurrences_bars(genus_counts_data['genus_count'], bins, labels, PLOTS_ROOT + domain + '_barplots_genus.png', domain, 'genus')
# plot_occurrences_bars(family_counts_data['family_count'], bins, labels, PLOTS_ROOT + domain + '_barplots_family.png', domain, 'family')