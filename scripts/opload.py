from pathlib import Path
import shutil
from tqdm import tqdm


#TODO: det er bare så du ligger mærke til kommentaren, det her kode sætter 
# basically bare i kø, ligesom i browseren, så selvom den siger den er færdig 
# arbjedes der stadig i baggrunden men det optager lgieosm ikke din browser, og du kan vælge en source :))

source = Path("/Users/sofiehavn/Downloads/IP102")
destination = Path("/Users/sofiehavn/Library/CloudStorage/GoogleDrive-sofiehavn62@gmail.com/.shortcut-targets-by-id/1ixWPReCx4nQYY_SkUPgiVQmvjB-cl2Ss/speciale/dataset")

# Find all files, including inside nested folders
files = [p for p in source.rglob("*") if p.is_file()]

for file in tqdm(files, desc="Copying to Google Drive", unit="file"):
    # Keep the same folder structure
    relative_path = file.relative_to(source)
    target = destination / relative_path

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(file, target)