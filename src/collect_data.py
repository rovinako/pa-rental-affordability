"""Download Pennsylvania tract data from the 2020–2024 ACS five-year release.

Run from the repository: python src/collect_data.py
The API key is read from CENSUS_API_KEY or requested without echoing it.
"""

import argparse
import csv
from datetime import datetime, timezone
from getpass import getpass
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

import requests


ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "https://api.census.gov/data/2024/acs/acs5"
ESTIMATES = [
    # Target ingredients: total, four burden categories, and not-computed count.
    "B25070_001E", "B25070_007E", "B25070_008E", "B25070_009E",
    "B25070_010E", "B25070_011E",
    "B19013_001E", "B25064_001E",  # Median household income and gross rent.
    "B23025_003E", "B23025_005E",  # Civilian labor force and unemployed.
    "B17001_001E", "B17001_002E",  # Poverty universe and below poverty.
    "B15003_001E", "B15003_022E", "B15003_023E", "B15003_024E",
    "B15003_025E",  # Adults 25+ and bachelor's or higher degree categories.
    "B25003_001E", "B25003_003E",  # Occupied homes and renter-occupied homes.
    "B25002_001E", "B25002_003E",  # All housing units and vacant units.
]
# Preserve margins of error for later quality assessment, alongside estimates.
VARIABLES = [item for code in ESTIMATES for item in (code, code[:-1] + "M")]


def fetch_json(url, params=None):
    """Avoid printing request URLs or exceptions that could expose an API key."""
    try:
        response = requests.get(url, params=params, timeout=90)
    except requests.RequestException:
        raise RuntimeError("Census request failed. Check your connection and retry.") from None
    # Census key failures redirect to HTML pages that return HTTP 200.
    # Inspect only the path; never print the URL, body, or query containing a key.
    error_page = urlsplit(response.url).path.rsplit("/", 1)[-1]
    if error_page == "invalid_key.html":
        raise RuntimeError(
            "Census rejected the supplied API key. Copy only the key code from your Census email, "
            "not the activation link, and confirm that this same key was activated."
        )
    if error_page == "missing_key.html":
        raise RuntimeError("Census did not receive an API key. Enter the key code at the hidden prompt.")
    if response.status_code != 200:
        raise RuntimeError(f"Census returned HTTP {response.status_code}. Check the key and retry.")
    try:
        return response.json()
    except ValueError:
        raise RuntimeError(
            "Census returned an unexpected non-JSON response, not a recognized key-error page. "
            "This may be a service or network issue. Retry with --check-key to isolate key access."
        ) from None


def normalize_key(value):
    """Handle accidental wrapping quotes, but reject URLs and internal spaces."""
    key = value.strip().strip("\"'\u201c\u201d\u2018\u2019").strip()
    if not re.fullmatch(r"[A-Za-z0-9]+", key):
        raise RuntimeError(
            "Enter only the API key code from the Census email, without a URL, 'key=', or spaces. "
            "Your input has not been sent."
        )
    return key


def validate_rows(payload):
    """Reject malformed responses before writing any raw data files."""
    if not isinstance(payload, list) or len(payload) < 2:
        raise RuntimeError("Census returned no tract rows.")
    header = payload[0]
    required = {"NAME", "state", "county", "tract", *VARIABLES}
    if not isinstance(header, list) or not required.issubset(header):
        raise RuntimeError("Census response is missing expected columns.")
    seen = set()
    for row in payload[1:]:
        if not isinstance(row, list) or len(row) != len(header):
            raise RuntimeError("Census returned an incomplete row.")
        values = dict(zip(header, row))
        geo = [values[name] for name in ("state", "county", "tract")]
        if any(not isinstance(v, str) or not v.isdigit() or len(v) != n
               for v, n in zip(geo, (2, 3, 6))) or geo[0] != "42":
            raise RuntimeError("Unexpected tract geography in Census response.")
        geoid = "".join(geo)
        if geoid in seen:
            raise RuntimeError("Census returned duplicate tract identifiers.")
        seen.add(geoid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true",
                        help="Verify variable definitions without requesting tract data or an API key.")
    parser.add_argument("--check-key", action="store_true",
                        help="Check the key using a small Pennsylvania query without saving data.")
    args = parser.parse_args()
    if args.metadata_only and args.check_key:
        parser.error("Choose --metadata-only or --check-key, not both.")
    key = None
    if not args.metadata_only:
        value = os.environ.get("CENSUS_API_KEY", "").strip()
        if not value and sys.stdin.isatty():
            value = getpass("Census API key (hidden): ").strip()
        if not value:
            raise RuntimeError("A Census API key is required. Run interactively to enter it, or set CENSUS_API_KEY.")
        key = normalize_key(value)
    if args.check_key:
        result = fetch_json(BASE_URL, {"get": "NAME", "for": "state:42", "key": key})
        if result != [["NAME", "state"], ["Pennsylvania", "42"]]:
            raise RuntimeError("Census returned unexpected data for the small key check.")
        print("Key accepted: Census returned Pennsylvania data. You can run the full collector.")
        return
    # Group metadata includes margin-of-error fields omitted by the global list.
    metadata = {}
    for group in sorted({code.split("_")[0] for code in ESTIMATES}):
        metadata.update(fetch_json(f"{BASE_URL}/groups/{group}.json")["variables"])
    missing = set(VARIABLES) - metadata.keys()
    if missing:
        raise RuntimeError(f"Unknown Census variables: {sorted(missing)}")
    if args.metadata_only:
        print(f"Verified {len(VARIABLES)} estimate/margin-of-error variables for the 2024 ACS.")
        return

    # 43 requested fields: below the API's 50-variable limit.
    public_params = {"get": ",".join(["NAME", *VARIABLES]), "for": "tract:*", "in": "state:42"}
    payload = fetch_json(BASE_URL, {**public_params, "key": key})
    validate_rows(payload)

    # A separate timestamped folder preserves previous downloads unchanged.
    now = datetime.now(timezone.utc)
    destination = ROOT / "data" / "raw" / now.strftime("acs2024_pa_%Y%m%dT%H%M%S_%fZ")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "response.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (destination / "tracts.csv").open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows(payload)
    (destination / "variables.json").write_text(
        json.dumps({code: metadata[code] for code in VARIABLES}, indent=2), encoding="utf-8"
    )
    (destination / "manifest.json").write_text(json.dumps({
        "source": BASE_URL, "parameters": public_params,
        "retrieved_at": now.isoformat(), "survey_period": "2020–2024",
        "rows": len(payload) - 1,
        "note": "Raw values retained, including Census missing-value codes. API key excluded.",
    }, indent=2), encoding="utf-8")
    print(f"Saved {len(payload) - 1:,} tracts to {destination}")
    print("When loading CSV with pandas, use dtype={'state': str, 'county': str, 'tract': str}.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
