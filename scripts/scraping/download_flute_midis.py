import requests
from bs4 import BeautifulSoup
import os

BASE_URL = 'http://www4.osk.3web.ne.jp/~kasumitu/eng.htm'
DOWNLOAD_DIR = 'flute_midis'
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def is_flute_only(instrument_text):
    text = instrument_text.strip().lower()
    return text in ['fl', 'flute']

def get_midi_links():
    response = requests.get(BASE_URL)
    response.encoding = 'utf-8'
    soup = BeautifulSoup(response.text, 'html.parser')
    midi_links = []
    for row in soup.find_all('tr'):
        cols = row.find_all('td')
        if len(cols) >= 4:
            instrument = cols[3].get_text()
            if is_flute_only(instrument):
                link_tag = cols[0].find('a')
                if link_tag and 'href' in link_tag.attrs:
                    href = link_tag['href']
                    if not href.startswith('http'):
                        href = os.path.join(os.path.dirname(BASE_URL), href)
                    midi_links.append(href)
    return midi_links

def download_midis(links):
    for idx, link in enumerate(links, start=1):
        try:
            filename = os.path.basename(link)
            filepath = os.path.join(DOWNLOAD_DIR, filename)
            print(f'Downloading {idx}/{len(links)}: {filename}')
            response = requests.get(link)
            with open(filepath, 'wb') as f:
                f.write(response.content)
        except Exception as e:
            print(f'Failed to download {link}: {e}')

def main():
    print('Fetching MIDI links...')
    midi_links = get_midi_links()
    print(f'Found {len(midi_links)} flute-only MIDI files.')
    download_midis(midi_links)
    print('Download completed.')

if __name__ == '__main__':
    main()