import pandas as pd

df = pd.read_csv('../data/gbif/plants/0001270-260915150036944/occurrence.txt', 
                usecols=['species'], 
                sep='\t', 
                low_memory=False,
                nrows=1000
                )

species_counts = df['species'].value_counts()

print(species_counts)