#!/usr/bin/env python3
import os
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://jazzomat.hfm-weimar.de/dbformat/synopsis/"
ROOT_FOLDER = "/Users/noamshamir/Documents/projects/noLZSS/data/songs/midi/sorted_jazz_solos"
NUM_PAGES = 456

os.makedirs(ROOT_FOLDER, exist_ok=True)

def sanitize(name):
    return name.replace("/", "-").replace("\\", "-").strip() or "Unknown"

for i in range(1, NUM_PAGES + 1):
    page_url = f"{BASE_URL}solo{i}.html"
    print(f"\nProcessing {page_url}...")

    try:
        response = requests.get(page_url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        groove = tonality = instrument = "Unknown"

        table = soup.find("table", class_="colwidths-given")
        if table:
            for row in table.find_all("tr"):
                header = row.find("td")
                data = header.find_next_sibling("td") if header else None
                if not header or not data:
                    continue
                label = header.get_text(strip=True).lower()
                value = sanitize(data.get_text(strip=True))
                if "groove" in label:
                    groove = value
                elif "tonality" in label:
                    tonality = value
                elif "instrument" in label:
                    instrument = value

        midi_link = None
        for a in soup.find_all("a", href=True):
            if "midi" in a.text.lower() and a["href"].lower().endswith(".mid"):
                midi_link = a["href"]
                break

        if midi_link:
            midi_url = midi_link if midi_link.startswith("http") else BASE_URL + midi_link
            midi_data = requests.get(midi_url).content
            folder_path = os.path.join(ROOT_FOLDER, groove, tonality, instrument)
            os.makedirs(folder_path, exist_ok=True)
            file_path = os.path.join(folder_path, f"solo{i}.mid")
            with open(file_path, "wb") as f:
                f.write(midi_data)
            print(f"✔ Downloaded to: {file_path}")
        else:
            print("⚠ No MIDI file found.")

    except Exception as e:
        print(f"Error on page {i}: {e}")