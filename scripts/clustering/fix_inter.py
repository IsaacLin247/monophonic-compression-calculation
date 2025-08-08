#!/usr/bin/env python3
import csv
import argparse
import sys

def trim_last7(input_path, output_path):
    with open(input_path, newline='', encoding='utf-8') as infile, \
         open(output_path, 'w', newline='', encoding='utf-8') as outfile:

        reader = csv.reader(infile)
        writer = csv.writer(outfile)

        for row in reader:
            if not row:
                writer.writerow(row)
                continue

            # Remove last 7 characters from the last column
            last = row[-1]
            if len(last) >= 7:
                row[-1] = last[:-7]
            else:
                # if shorter than 7 chars, drop entire content (or adjust as you like)
                row[-1] = ''

            writer.writerow(row)

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description='Trim last 7 chars from the final column of each CSV row.')
    p.add_argument('input_csv', help='Path to input CSV file')
    p.add_argument('output_csv', help='Path to write the modified CSV')
    args = p.parse_args()

    try:
        trim_last7(args.input_csv, args.output_csv)
    except FileNotFoundError as e:
        sys.exit(f'Error: {e}')
    except csv.Error as e:
        sys.exit(f'CSV error: {e}')

    print(f'Processed "{args.input_csv}" → "{args.output_csv}"') 