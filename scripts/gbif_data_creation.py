import pandas as pd
import matplotlib.pyplot as plt
import time
from tqdm import tqdm


t1 = time.time()

domain = 'plants'
print(domain)

#species_counts_file_path = '../data/gbif/plants/occurrences/species_counts.csv'
#file_path = '../data/gbif/plants/occurrences/occurrence.txt'
file_path = '../data/gbif/'+ domain + '/occurrences/occurrence.txt'
species_counts_file_path = '../data/gbif/'+ domain + '/occurrences/counts.csv'
FIGURE_NAME = '../plots/barplots_'+ domain + '.png'

chunksize = 100

with open(file_path, "r", encoding="utf-8") as f:
    total_rows = sum(1 for _ in f) - 1

chunks = []
with tqdm(total=total_rows, desc="Loading CSV", unit="rows") as pbar:  #
    for chunk in pd.read_csv(file_path,usecols=['species', 'genus', 'family'], 
                 sep='\t', 
                 low_memory=False,
                 chunksize=chunksize):  #
        chunks.append(chunk)
        pbar.update(len(chunk))  #

df = pd.concat(chunks, ignore_index=True)  #
family_nans_sum = df['family'].isna().sum()

print("Total rows:", len(df))

species_counts = df['species'].value_counts().rename("species_count")
genus_counts = df['genus'].value_counts().rename("genus_count")
family_counts = df['family'].value_counts().rename("family_count")

missing_species_df = df[df['species'].isna()]
not_nan_species_df = df[df['species'].notna()]
print(missing_species_df.head())
print(not_nan_species_df.head())

#print("Genus nans missing species:", missing_species_df['genus'].isna().sum())
#print("Genus nans not nan species:", not_nan_species_df['genus'].isna().sum())

counts_df = not_nan_species_df[['species', 'genus', 'family']].drop_duplicates('species')
counts_df = pd.concat([counts_df, missing_species_df])

# add species_counts to df
counts_df = counts_df.join(species_counts, on="species", how="left")
counts_df = counts_df.join(genus_counts, on='genus', how='left') 
counts_df = counts_df.join(family_counts, on='family', how='left')
print("Family nans b4:", counts_df['family'].isna().sum())
counts_df = counts_df[counts_df['family'].notna()]

print("Species nans:", counts_df['species'].isna().sum())
print("Genus nans:", counts_df['genus'].isna().sum())
print("Family nans:", counts_df['family'].isna().sum())

print("df len", len(df))
print("Total number of samples: ", len(df) - df['family'].isna().sum())

counts_df.to_csv(species_counts_file_path, index=False, header=True)



