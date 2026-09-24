import pandas as pd
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
from config import EXTERNAL_GBIF

t1 = time.time()

domain = 'insects'

#FLAG = 'EUROPE'
#GEO_LEVEL = 'continent'
FLAG = 'DK'
GEO_LEVEL = 'countryCode'
print(domain)
print(FLAG)
print(GEO_LEVEL)
#species_counts_file_path = '../data/gbif/plants/occurrences/species_counts.csv'
#file_path = '../data/gbif/plants/occurrences/occurrence.txt'
file_path = EXTERNAL_GBIF + domain + '/occurrences/occurrence.txt'
species_counts_file_path = EXTERNAL_GBIF + domain + '/occurrences/counts' + FLAG + '.csv'
FIGURE_NAME = '../plots/barplots_'+ domain + '.png'

chunksize = 100

with open(file_path, "r", encoding="utf-8") as f:
    total_rows = sum(1 for _ in f) - 1

chunks = []
with tqdm(total=total_rows, desc="Loading CSV", unit="rows") as pbar:  #
    for chunk in pd.read_csv(file_path,usecols=['species', 'genus', 'family', 'class', 'gbifID', 'continent', 'countryCode'], 
                 sep='\t', 
                 low_memory=False,
                 chunksize=chunksize):  #
        chunks.append(chunk)
        pbar.update(len(chunk))  #

df = pd.concat(chunks, ignore_index=True)  #

number_of_nans_continent = df['continent'].isna()
print("number of nans in continent", number_of_nans_continent )

number_of_nans_country = df['countryCode'].isna()
print("number of nans in countryCode", number_of_nans_country )


df = df[df[GEO_LEVEL] == FLAG]

family_nans_sum = df['family'].isna().sum()

print("Total rows:", len(df))

print(df['class'].value_counts())

df = df.drop_duplicates('gbifID')

print("After droppping duplicates on gbifID: ", len(df))

# remove if class is not Insecta or Arachnida
df = df[df['class'].isin(['Insecta', 'Arachnida'])]

print("Classes after")
print(df['class'].value_counts())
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

print(counts_df.head())

only_one_species_df = counts_df[counts_df["species_count"] < 2]
print("Len of only one species: ", len(only_one_species_df))
only_one_genus_df = counts_df[counts_df["genus_count"] < 2]
print("Len of only one genus: ", len(only_one_genus_df))
only_one_family_df = counts_df[counts_df["family_count"] < 2]
print("Len of only one family: ", len(only_one_family_df))

df_small = df[~df['species'].isin(only_one_species_df['species'])]
df_small = df_small[~df_small['genus'].isin(only_one_genus_df['genus'])]
df_small = df_small[~df_small['family'].isin(only_one_family_df['family'])]
print(len(df_small))

print("Species nans:", counts_df['species'].isna().sum())
print("Genus nans:", counts_df['genus'].isna().sum())
print("Family nans:", counts_df['family'].isna().sum())

print("df len", len(df))
print("number ")
print("Total number of samples: ", len(df) - df['family'].isna().sum())
print("Total number of samples without small classes: ", len(df_small))

counts_df.to_csv(species_counts_file_path, index=False, header=True)



