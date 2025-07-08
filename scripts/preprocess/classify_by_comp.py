import os
import shutil
import logging

SOURCE_DIR = '/Users/noamshamir/Downloads/MCCC'
DEST_DIR = '/Users/noamshamir/Downloads/Classified_MCCC'

composer_map = {
    "Alkan, Charles-Valentin": "Romantic",
    "Bach, Johann Sebastian": "Baroque",
    "Bartók, Béla": "Modern",
    "Beethoven, Ludwig van": "Romantic",
    "Brahms, Johannes": "Romantic",
    "Chopin, Frédéric": "Romantic",
    "Clementi, Muzio": "Classical",
    "Debussy, Claude": "Impressionist",
    "Dvořák, Antonín": "Romantic",
    "Elgar, Edward": "Romantic",
    "Fauré, Gabriel": "Impressionist",
    "Grieg, Edvard": "Romantic",
    "Handel, George Frideric": "Baroque",
    "Haydn, Joseph": "Classical",
    "Henselt, Adolf von": "Romantic",
    "Hindemith, Paul": "Modern",
    "Kreisler, Fritz": "Romantic",
    "Liszt, Franz": "Romantic",
    "Mendelssohn, Felix": "Romantic",
    "Mozart, Wolfgang Amadeus": "Classical",
    "Mussorgsky, Modest": "Romantic",
    "Poulenc, Francis": "Modern",
    "Rachmaninoff, Sergei": "Romantic",
    "Ravel, Maurice": "Impressionist",
    "Rossini, Gioacchino": "Romantic",
    "Saint-Saëns, Camille": "Romantic",
    "Satie, Erik": "Impressionist",
    "Schubert, Franz": "Romantic",
    "Schumann, Robert": "Romantic",
    "Sibelius, Jean": "Modern",
    "Smetana, Bedřich": "Romantic",
    "Vaughan Williams, Ralph": "Modern"
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

os.makedirs(DEST_DIR, exist_ok=True)
for genre in set(composer_map.values()):
    os.makedirs(os.path.join(DEST_DIR, genre), exist_ok=True)

def normalize(name):
    return name.lower().replace(" ", "").replace(",", "").replace("́", "").replace("-", "")

for filename in os.listdir(SOURCE_DIR):
    full_path = os.path.join(SOURCE_DIR, filename)
    if not os.path.isfile(full_path):
        continue

    composer_found = False

    try:
        with open(full_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith("!!!COM:"):
                    raw_composer = line.split(":", 1)[1].strip()
                    norm_composer = normalize(raw_composer)

                    for known, genre in composer_map.items():
                        if normalize(known) in norm_composer or norm_composer in normalize(known):
                            dest_path = os.path.join(DEST_DIR, genre, filename)
                            shutil.copy2(full_path, dest_path)
                            logging.info(f"Copied {filename} to {genre} ({known})")
                            composer_found = True
                            break
                if composer_found:
                    break

        if not composer_found:
            logging.warning(f"Composer not matched: {filename}")

    except Exception as e:
        logging.error(f"Error processing {filename}: {e}")