import pandas as pd
import matplotlib as plt
import time
from tqdm import tqdm


t1 = time.time()


file_path = '../data/gbif/plants/occurrences/occurrence.txt'
chunksize = 100

with open(file_path, "r", encoding="utf-8") as f:
    total_rows = sum(1 for _ in f) - 1

chunks = []
with tqdm(total=total_rows, desc="Loading CSV", unit="rows") as pbar:  #
    for chunk in pd.read_csv(file_path,usecols=['species'], 
                 sep='\t', 
                 low_memory=False,
                 chunksize=chunksize):  #
        chunks.append(chunk)
        pbar.update(len(chunk))  #

df = pd.concat(chunks, ignore_index=True)  #








# df = pd.read_csv('../data/gbif/plants/occurrences/occurrence.txt', 
#                 usecols=['species'], 
#                 sep='\t', 
#                 low_memory=False
#                 )

species_counts = df['species'].value_counts()

print(species_counts)

species_counts.to_csv('../data/gbif/plants/occurrences/species_counts.csv', index=True, header=True)

bins = [0, 1, 10, 100, 1000, 10000, 50000, 100000, float('inf')]
labels = ['1', '2-10', '11-100', '101-1k', '1k-10k', '10k-50k', '50k-100k', '100k+']

binned_data = pd.cut(species_counts, bins=bins, labels=labels)
counts = binned_data.value_counts().reindex(labels)

plt.figure(figsize=(10, 6))
bars = plt.bar(counts.index, counts.values, color='#4C72B0', edgecolor='black')

print(("for bar in bars"))
for bar in bars:
    yval = bar.get_height()
    if pd.notna(yval) and yval > 0:
        # Multiply by 1.1 on a log scale to place the text slightly above the bar
        plt.text(bar.get_x() + bar.get_width()/2, yval * 1.1, int(yval), ha='center', va='bottom')

plt.title('Number of Species by Sample Count Range', fontsize=14, pad=15)
plt.xlabel('Number of Samples per Species', fontsize=12)
plt.ylabel('Count of Species', fontsize=12)

# Use a log scale so massively different ranges can be seen on the same chart
plt.yscale('log')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

t2 = time.time()
print(f"Time taken: {t2 - t1:.2f} seconds")

plt.show()

