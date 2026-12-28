"""Offline verification and paired descriptive summaries. No inference or API access."""

import csv


def save(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
