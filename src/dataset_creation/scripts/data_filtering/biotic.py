import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import requests
import urllib.parse
from src.dataset_creation.config import EXTERNAL_GBIF
import pandas as pd 
from tqdm import tqdm

CROP_LIST = 'fao_short'

# Major European arable crops
EUROPEAN_ARABLE_CROPS_EXTENDED = [
    "Triticum aestivum",  # Wheat
    "Hordeum vulgare",    # Barley
    "Avena sativa",       # Oats
    "Zea mays",           # Maize
    "Solanum tuberosum",  # Potato
    "Beta vulgaris",      # Sugar beet
    "Brassica napus",     # Oilseed rape
    "Vicia faba",         # Field bean
    "Pisum sativum",      # Pea
    "Helianthus annuus",  # Sunflower
    "Allium cepa",        # Onion
    "Allium sativum",      # Garlic
    "Daucus carota",       # Carrot
    "Allium fistulosum", "Allium ampeloprasum",
    "Allium lineare", "Allium paradoxum", "Allium narcissiflorum", "Allium suaveolens", 
    "Allium ericetorum", "Allium carinatum", "Allium rotundum", "Allium lusitanicum", 
    "Allium nigrum", "Allium victorialis",
    "Lupinus albus", "Lupinus angustifolius",
    "Medicago carstiensis", "Medicago arabica", "Medicago polymorpha", "Medicago orbicularis", 
    "Medicago minima", "Medicago prostrata", "Medicago rigidula", "Medicago xvaria",
    "Cucurbita argyrosperma", 
    "Cucurbita ficifolia", 
    "Cucurbita maxima", 
    "Cucurbita moschata", 
    "Cucurbita pepo"
]

EUROPEAN_ARABLE_CROPS_SHORT = [
    "Zea mays",
    "Beta vulgaris",
    "Glycine max",
    "Helianthus annuus",
    "Solanum tuberosum",
    "Pisum sativum",
    "Phaseolus vulgaris",
    "Vicia faba",
    "Cucurbita argyrosperma", 
    "Cucurbita ficifolia", 
    "Cucurbita maxima", 
    "Cucurbita moschata", 
    "Cucurbita pepo"
]

EUROPEAN_ARABLE_CROPS = pd.read_csv(f"../data/scientific_names/crops.txt", header=None)[0].dropna().tolist()

ALLOWED_LINEAGES = [
    "plantae", "archaeplastida", "streptophyta", "tracheophyta", "embryophytes", 
    "magnoliophyta", "spermatophytes", "angiosperms",
    "insecta", "arachnida"
]

# Interaction categories based on GloBI ontology
PEST_INTERACTIONS = ["eats", "herbivoreOf", "pathogenOf", "parasiteOf", "infect"]
POLLINATOR_INTERACTIONS = ["pollinates", "visitsFlowersOf", "visits"]
PREDATOR_INTERACTIONS = ["preysOn", "parasitizes"]
GENERAL_INTERACTIONS = ["interactsWith"]

unknowns_list = []
no_interaction_list = []
interaction_list = []
general_interaction_list = []

def classify_species(scientific_name, extended_list = False):
    encoded_name = urllib.parse.quote(scientific_name)
    url = f"https://api.globalbioticinteractions.org/interaction?sourceTaxon={encoded_name}"
    
    headers = {"Accept": "application/json"}
    
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        #print(f"Error querying GloBI for {scientific_name}: {e}")
        return 'Unknown'
    
    if not data or "data" not in data or not data["data"]:
        #print(f"--- Classification Report: {scientific_name} ---")
        #print("Role: Neutral or Unknown (No specific interactions found).\n")
        return 'Unknown'

    columns = data.get("columns", [])
    try:
        type_idx = columns.index("interaction_type")
        target_idx = columns.index("target_taxon_name")
        target_path_idx = columns.index("target_taxon_path")
    except ValueError:
        type_idx = 3
        target_idx = 5
        target_path_idx = 12

    roles = {
        "Pollinator": set(),
        "Pest": set(),
        "Natural Enemy": set(),
        "General": set()
    }

    for interaction in data["data"]:
        
        if len(interaction) <= max(type_idx, target_idx):
            continue

        interaction_type = str(interaction[type_idx])
        target_taxon = str(interaction[target_idx])
        # if scientific_name == 'Bombus terrestris':
        #     print(target_path)
        
        if target_path_idx is not None and len(interaction) > target_path_idx and interaction[target_path_idx]:
            target_path = str(interaction[target_path_idx]).lower()
            
            # If a path IS present, enforce that it must match an allowed lineage
            
            if not any(term in target_path for term in ALLOWED_LINEAGES):
                continue

        crop_list = EUROPEAN_ARABLE_CROPS_EXTENDED if extended_list else EUROPEAN_ARABLE_CROPS

        if interaction_type in POLLINATOR_INTERACTIONS:
            for crop in crop_list:
                if crop.lower() in target_taxon.lower():
                    roles["Pollinator"].add(crop)
                    
        elif interaction_type in PEST_INTERACTIONS:
            for crop in crop_list:
                if crop.lower() in target_taxon.lower():
                    roles["Pest"].add(crop)
                    # if scientific_name == 'Bombus terrestris':
                    #     print(interaction_type)
                    #     print(target_taxon)
        
        elif interaction_type in GENERAL_INTERACTIONS:
            for crop in crop_list:
                if crop.lower() in target_taxon.lower():
                    roles["General"].add(crop)
                    
        elif interaction_type in PREDATOR_INTERACTIONS:
            # Filter out self-predation and cannibalism
            if scientific_name.lower() not in target_taxon.lower() and target_taxon.lower() not in scientific_name.lower():
                #if target_taxon.lower() 
                roles["Natural Enemy"].add(target_taxon)
                # if scientific_name == 'Bombus terrestris':
                #     print(interaction_type)
                #     print(target_taxon)

    # Resolve overlaps: if it pollinates a crop, ignore 'eats' interactions for that same crop
    for pollinated_crop in list(roles["Pollinator"]):
        if pollinated_crop in roles["Pest"]:
            roles["Pest"].remove(pollinated_crop)

    #print(f"--- Classification Report: {scientific_name} ---")
    
    is_pollinator = len(roles["Pollinator"]) > 0
    is_pest = len(roles["Pest"]) > 0
    is_enemy = len(roles["Natural Enemy"]) > 0
    is_general = len(roles["General"]) > 0
    
    if not (is_pollinator or is_pest or is_enemy or is_general):
        #print("Role: Neutral or Unknown (No specific interactions with tracked crops/pests found).")
        return 'No interaction'

    # if is_general:
    #     return 'General interaction'

    # if is_pollinator:
    #     print("Role: POLLINATOR")
    #     print(f"  -> Interacts with crops: {', '.join(roles['Pollinator'])}")
        
    # if is_pest:
    #     print("Role: AGRICULTURAL PEST")
    #     print(f"  -> Damages crops: {', '.join(roles['Pest'])}")
        
    # if is_enemy:
    #     print("Role: NATURAL ENEMY (Predator/Parasitoid)")
    #     prey_list = list(roles["Natural Enemy"])
    #     display_prey = ", ".join(prey_list[:5])
    #     more_count = len(prey_list) - 5
    #     if more_count > 0:
    #         display_prey += f", and {more_count} others"
    #     print(f"  -> Preys on/Parasitizes: {display_prey}")
    # print("\n")
    return 'Interaction'

if __name__ == "__main__":

    # read species from csv 
    FLAG ='EUROPE'

    species_counts_file_path = EXTERNAL_GBIF + 'insects' + '/occurrences/first_filtering/species_counts_' + FLAG + '.csv'
    all_insect_species_df = pd.read_csv(species_counts_file_path) 
    all_insect_species = all_insect_species_df['species']

    print(f"Reading from {species_counts_file_path}")
    print(f"Total number of species: ", len(all_insect_species))

    for species in tqdm(all_insect_species, desc="Classifying species", unit="species"):
        class_str = classify_species(species)
        if class_str == "Unknown":
            unknowns_list.append(species)
        elif class_str == "No interaction":
            no_interaction_list.append(species)
        elif class_str == "Interaction":
            interaction_list.append(species)
        elif class_str == "General interaction":
            general_interaction_list.append(species)

    print(f"Could not find data for {len(unknowns_list)} species")
    print(f"Found no interaction for {len(no_interaction_list)} species")
    print(f"Found interactions for {len(interaction_list)} species")
    print(f"Found general interactions for {len(general_interaction_list)} species")

    unknowns_df = pd.DataFrame({"species": unknowns_list})
    no_interaction_df = pd.DataFrame({"species": no_interaction_list})
    interaction_df = pd.DataFrame({"species": interaction_list})
    general_interaction_df = pd.DataFrame({"species": general_interaction_list})

    out_dir = EXTERNAL_GBIF + 'insects' + '/occurrences/filtered_species/'
    unknowns_df.to_csv(out_dir + f"species_no_data_{FLAG}_{CROP_LIST}.csv")
    no_interaction_df.to_csv(out_dir + f"species_no_interaction_{FLAG}_{CROP_LIST}.csv")
    interaction_df.to_csv(out_dir + f"species_interactions_{FLAG}_{CROP_LIST}.csv")
    general_interaction_df.to_csv(out_dir + f"species_general_interactions_{FLAG}_{CROP_LIST}.csv")

  

    