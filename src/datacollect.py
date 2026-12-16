
import arxiv
import csv
import re

from pathlib import Path
from datetime import datetime, timezone


OUTPUT_FILE = Path("data/arxiv_papers.csv")

START_YEAR = 2018
PAPERS_PER_DIRECTION = 60

CATEGORIES = [
    "cs.AI",
    "cs.LG",
    "cs.CL",
    "cs.CV",
    "cs.IR",
    "stat.ML"
]

today = datetime.now(timezone.utc).date()

client = arxiv.Client(
    page_size=100,
    delay_seconds=3,
    num_retries=5
)

papers = {}

total_queries = (
    len(CATEGORIES) *
    (today.year - START_YEAR + 1) *
    2
)

query_number = 0

for category in CATEGORIES:

    for year in range(START_YEAR, today.year + 1):

        # Define the date interval for this year
        start_date = f"{year}01010000"

        if year == today.year:
            end_date = today.strftime("%Y%m%d") + "2359"
        else:
            end_date = f"{year}12312359"

        date_filter = (
            f"submittedDate:[{start_date} TO {end_date}]"
        )

        query = f"cat:{category} AND {date_filter}"

        # Fetch from both ends of the year
        directions = [
            arxiv.SortOrder.Ascending,
            arxiv.SortOrder.Descending
        ]

        for direction in directions:

            query_number += 1

            print(
                f"\nQuery {query_number}/{total_queries}: "
                f"{category}, {year}, {direction.value}",
                flush=True
            )

            search = arxiv.Search(
                query=query,
                max_results=PAPERS_PER_DIRECTION,
                sort_by=arxiv.SortCriterion.SubmittedDate,
                sort_order=direction
            )

            try:
                for result in client.results(search):

                    # Remove version suffix for deduplication
                    short_id = result.entry_id.rsplit("/", 1)[-1]
                    base_id = re.sub(r"v\d+$", "", short_id)

                    if base_id in papers:
                        continue

                    papers[base_id] = {
                        "id": base_id,
                        "title": " ".join(result.title.split()),
                        "abstract": " ".join(result.summary.split()),
                        "authors": "; ".join(
                            author.name for author in result.authors
                        ),
                        "published": result.published.date().isoformat(),
                        "category": result.primary_category,
                        "url": result.entry_id
                    }

            except Exception as error:
                print(
                    f"Query failed: {category}, {year}, "
                    f"{direction.value}: {error}",
                    flush=True
                )

print("\nSaving collected papers...", flush=True)

if not papers:
    raise RuntimeError("No papers were collected.")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "id", "title", "abstract", "authors",
    "published", "category", "url"
]

with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(papers.values())

print(f"\nTotal unique papers: {len(papers)}")
print(f"Saved to: {OUTPUT_FILE}")


from collections import Counter

year_counts = Counter(
    paper["published"][:4] for paper in papers.values()
)

category_counts = Counter(
    paper["category"] for paper in papers.values()
)

print("\nPapers by year:")
for year, count in sorted(year_counts.items()):
    print(f"{year}: {count}")

print("\nPapers by primary category:")
for category, count in sorted(category_counts.items()):
    print(f"{category}: {count}")
