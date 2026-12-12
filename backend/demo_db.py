"""
Add, view and remove facilities in the database, for demonstrations.

Run from the backend folder:
    python demo_db.py add       asks for the details, then INSERTs a new facility
    python demo_db.py find      search facilities by name
    python demo_db.py added     list facilities added with this script
    python demo_db.py remove    DELETE a facility you added (asks for its ID)
    python demo_db.py counts    total facilities and count per level
    python demo_db.py log       last 5 rows of the usage log

The app reads the database on every search, so changes show up
without restarting the server.
"""
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).parent
DB = HERE / "database.sqlite"
LOG_DB = HERE / "prediction_log.sqlite"
PREFIX = "DEMO"

# Same coordinates as the town list in the app, so a demo facility shows at 0.0 km.
TOWNS = {
    "nairobi": (-1.2921, 36.8219), "mombasa": (-4.0435, 39.6682), "kisumu": (-0.0917, 34.7680),
    "nakuru": (-0.3031, 36.0800), "eldoret": (0.5143, 35.2698), "nyeri": (-0.4201, 36.9476),
    "meru": (0.0467, 37.649), "machakos": (-1.5177, 37.2634), "kakamega": (0.2827, 34.7519),
    "kitale": (1.0157, 35.0062), "garissa": (-0.4532, 39.6461), "malindi": (-3.2192, 40.1169),
    "lodwar": (3.1191, 35.5973),
}
TYPES = {2: "Dispensary", 3: "Health Centre", 4: "Sub-County Hospital", 5: "County Referral Hospital", 6: "National Referral Hospital"}


def ask(prompt, default=None):
    text = input(f"{prompt}{f' [{default}]' if default is not None else ''}: ").strip()
    return text or default


def add():
    print("Add a facility (press Enter to accept the value in brackets)")
    name = ask("Facility name")
    while not name:
        name = ask("Facility name (required)")
    level = ask("KEPH level, 2 to 6", "3")
    while not (level.isdigit() and 2 <= int(level) <= 6):
        level = ask("KEPH level must be a number from 2 to 6", "3")
    level = int(level)
    place = ask("Town (" + ", ".join(t.title() for t in TOWNS) + ") or 'coords'", "Nairobi").lower()
    if place in TOWNS:
        lat, lon = TOWNS[place]
        county = place.title()
    else:
        lat = float(ask("Latitude (Kenya is about -4.7 to 5.0)"))
        lon = float(ask("Longitude (Kenya is about 33.9 to 41.9)"))
        county = ask("County", "Unknown")
    owner = ask("Ownership (Public / Private / Faith-based)", "Public")

    with sqlite3.connect(DB) as c:
        n = c.execute("SELECT COUNT(*) FROM facilities WHERE facility_id LIKE ?", (PREFIX + "%",)).fetchone()[0]
        fid = f"{PREFIX}{n + 1:03d}"
        while c.execute("SELECT 1 FROM facilities WHERE facility_id = ?", (fid,)).fetchone():
            n += 1
            fid = f"{PREFIX}{n + 1:03d}"
        row = (fid, name, level, TYPES[level], county, county, lat, lon, TYPES[level], owner)
        c.execute(
            "INSERT INTO facilities (facility_id, facility_name, keph_level, facility_type, county, "
            "sub_county, latitude, longitude, services_offered, ownership) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            row)
    print(f"\nINSERTED {fid}: {name}, level {level}, {county} ({lat}, {lon}), {owner}")
    print("In the app: Find a facility -> pick", county if place in TOWNS else "these coordinates", "-> it should be at the top.")
    counts()


def find():
    q = ask("Part of the facility name")
    with sqlite3.connect(DB) as c:
        rows = c.execute(
            "SELECT facility_id, facility_name, keph_level, county FROM facilities "
            "WHERE facility_name LIKE ? ORDER BY facility_name LIMIT 15", (f"%{q}%",)).fetchall()
    print(f"{len(rows)} found (showing up to 15):")
    for r in rows:
        print("  ", r)


def added():
    with sqlite3.connect(DB) as c:
        rows = c.execute(
            "SELECT facility_id, facility_name, keph_level, county, latitude, longitude, ownership "
            "FROM facilities WHERE facility_id LIKE ?", (PREFIX + "%",)).fetchall()
    if not rows:
        print("No facilities added with this script.")
    for r in rows:
        print("  ", r)


def remove():
    added()
    fid = ask("ID to delete (e.g. DEMO001), or 'all'")
    with sqlite3.connect(DB) as c:
        if fid and fid.lower() == "all":
            n = c.execute("DELETE FROM facilities WHERE facility_id LIKE ?", (PREFIX + "%",)).rowcount
        elif fid and fid.upper().startswith(PREFIX):
            n = c.execute("DELETE FROM facilities WHERE facility_id = ?", (fid.upper(),)).rowcount
        else:
            print("Only facilities added with this script (IDs starting DEMO) can be deleted here.")
            return
    print(f"DELETED {n} row(s).")
    counts()


def counts():
    with sqlite3.connect(DB) as c:
        total = c.execute("SELECT COUNT(*) FROM facilities").fetchone()[0]
        per = c.execute("SELECT keph_level, COUNT(*) FROM facilities GROUP BY keph_level ORDER BY keph_level").fetchall()
    print("Total facilities:", total, "|", ", ".join(f"L{l}: {n}" for l, n in per))


def log():
    if not LOG_DB.exists():
        print("No usage log yet. Run a symptom check in the app first.")
        return
    with sqlite3.connect(LOG_DB) as c:
        total = c.execute("SELECT COUNT(*) FROM prediction_log").fetchone()[0]
        rows = c.execute(
            "SELECT timestamp, predicted_disease, ROUND(confidence, 2), recommended_keph_level, "
            "red_flag_triggered, symptom_count FROM prediction_log ORDER BY id DESC LIMIT 5").fetchall()
    print("Rows in usage log:", total)
    print("Newest 5 (time, condition, confidence, level, emergency, no. of symptoms):")
    for r in rows:
        print("  ", r)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "counts"
    {"add": add, "find": find, "added": added, "remove": remove, "counts": counts, "log": log}.get(cmd, counts)()
