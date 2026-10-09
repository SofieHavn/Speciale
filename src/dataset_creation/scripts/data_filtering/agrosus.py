import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import re
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlencode

import urllib.parse
from config import EXTERNAL_GBIF
import pandas as pd 
from tqdm import tqdm


BASE_URL = "https://agrosus.eu/weeds-database/"

# Scientific crop name -> AGROSUS name
# this list is made by taking from our fao crops list the corresponding possible options from agrosus website dropdown
# top 20
TARGET_CROPS = [
    "Wheat",       # Triticum aestivum
    "Sunflower",   # Helianthus annuus
    "Barley",      # Hordeum vulgare
    "Maize",       # Zea mays
    "Rapeseed",    # Brassica napus
    "Soybean",     # Glycine max
    "Oat",         # Avena sativa
    "Potato",      # Solanum tuberosum
    "Sugar beet",  # Beta vulgaris
    "Beans",       # Vicia faba
    "Triticale",   # × Triticosecale
    "Rye",         # Secale cereale
    "Rice",        # Oryza sativa
    "Tomato",      # Solanum lycopersicum
]


def normalize(text):
    """Normalize text for reliable comparison."""
    return re.sub(r"\s+", " ", text.strip().lower())


def search_agrosus(scientific_name):
    params = {
        "lang": "en",
        "name_sc": scientific_name
    }

    url = f"{BASE_URL}?{urlencode(params)}"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/140.0 Safari/537.36"
        )
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            cells = row.find_all(["td", "th"])

            if not cells:
                continue

            values = [
                cell.get_text(" ", strip=True)
                for cell in cells
            ]

            if any(
                scientific_name.lower() in value.lower()
                for value in values
            ):
                return values

    return None


def crop_is_present(crop_name, agrosus_crop_text):
    """
    Check whether a complete crop name occurs in the AGROSUS
    crop field.

    Handles names such as:
        Maize
        Soybean
        Potato
        Sugar beet
    """

    crop_name = normalize(crop_name)
    crop_text = normalize(agrosus_crop_text)

    # Word-boundary search.
    pattern = r"\b" + re.escape(crop_name) + r"\b"

    return re.search(pattern, crop_text) is not None


def check_target_crops(result_row):
    if not result_row:
        return {
            "found": False,
            "matching_crops": []
        }

    # AGROSUS structure:
    #
    # [0] empty
    # [1] Scientific name
    # [2] Common names
    # [3] Type
    # [4] Life cycle
    # [5] Crops
    #
    crop_field = result_row[5]
    print(crop_field)

    matching_crops = []

    target_crops = TARGET_CROPS
    print(target_crops)

    for target_crop in target_crops: 
        if crop_is_present(target_crop, crop_field): 
            matching_crops.append(target_crop)

    return {
        "found": bool(matching_crops),
        "matching_crops": matching_crops,
        "agrosus_crops": crop_field
    }


def query_weed(scientific_name):
    result = search_agrosus(scientific_name)

    if result is None:
        return {
            "weed": scientific_name,
            "found": False,
            "matches": [],
            "agrosus_crops": None
        }

    crop_result = check_target_crops(
        result
    )

    return {
        "weed": scientific_name,
        "found": True,
        "matches": crop_result["matching_crops"],
        "agrosus_crops": crop_result["agrosus_crops"],
        "raw_result": result
    }


if __name__ == "__main__":

    weeds_list = []
    no_data_list = []
    not_in_crops_list = []

    # read species from csv 
    FLAG ='EUROPE'
    CROP_LIST = 'fao_short'
    species_counts_file_path = EXTERNAL_GBIF + 'plants' + '/occurrences/first_filtering/species_counts_' + FLAG + '.csv'
    all_plant_species_df = pd.read_csv(species_counts_file_path) 
    all_plant_species = all_plant_species_df['species']

    print(f"Reading from {species_counts_file_path}")
    print(f"Total number of species: ", len(all_plant_species))

    for weed in tqdm(all_plant_species, desc="Classifying species", unit="species"):
        result = query_weed(weed)

        print(f"Weed: {result['weed']}")
        print(f"Found in AGROSUS: {result['found']}")
        print(f"AGROSUS crops: {result['agrosus_crops']}")
        print(f"Target crop matches: {result['matches']}")

        if result['found']:
            if len(result['matches']) > 0:
                weeds_list.append(weed)
            else:
                not_in_crops_list.append(weed)
        else:
            no_data_list.append(weed)

    print(f"Could not find data for {len(no_data_list)} species")
    print(f"Found no interaction for {len(not_in_crops_list)} species")
    print(f"Found interactions for {len(weeds_list)} species")

    no_data_df = pd.DataFrame({"species": no_data_list})
    not_in_crops_df = pd.DataFrame({"species": not_in_crops_list})
    weeds_df = pd.DataFrame({"species": weeds_list})

    out_dir = EXTERNAL_GBIF + 'plants' + '/occurrences/'
    
    no_data_df.to_csv(out_dir + f"species_no_data_{FLAG}_{CROP_LIST}.csv")
    not_in_crops_df.to_csv(out_dir + f"species_no_interaction_{FLAG}_{CROP_LIST}.csv")
    weeds_df.to_csv(out_dir + f"species_interactions_{FLAG}_{CROP_LIST}.csv")
