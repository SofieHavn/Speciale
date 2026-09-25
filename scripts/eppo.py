import requests
import json

API_KEY = "1f0450ed5f0740b2986bf77200a3fa2d"
SPECIES = "Zea mays"

headers = {
    "Accept": "application/json",
    "X-Api-Key": API_KEY
}

# 1. Fetch the data to get the EPPOCODE
url_1 = "https://api.eppo.int/gd/v2/tools/name2codes"
# Using the params argument automatically handles URL-encoding the space
response_1 = requests.get(url_1, headers=headers, params={"name": SPECIES})

if response_1.status_code == 200:
    data = response_1.json()
    
    if data and len(data) > 0:
        # 2. Extract the EPPOCODE
        eppocode = data[0].get("eppocode")
        print(f"Extracted EPPOCODE: {eppocode}")
        
        # 3. Pass the extracted variable into the second API call
        url_2 = f"https://api.eppo.int/gd/v2/taxons/taxon/{eppocode}/pests"
        response_2 = requests.get(url_2, headers=headers)
        
        if response_2.status_code == 200:
            # Print the formatted JSON response
            print(json.dumps(response_2.json(), indent=2))
        else:
            print(f"Second request failed with status code {response_2.status_code}")
    else:
        print("No matches found for that species.")
else:
    print(f"First request failed with status code {response_1.status_code}")

# url_3 = "https://api.globalbioticinteractions.org/interaction?sourceTaxon=Bombus%20terrestris&interactionType=pollinates"
# response_3 = requests.get(url_3)
# if response_2.status_code == 200:
#     # Print the formatted JSON response
#     print(json.dumps(response_3.json(), indent=2))
# else:
#     print(f"Second request failed with status code {response_3.status_code}")