"""
Deterministic generator for the scaled 200-ticket benchmark corpus and labeled
query set used to compare BM25 'or', 'and_fallback', and MUST-constraint
filtering without modifying the 30-row demo corpus (data/tickets.csv).

Usage:
    python3 scripts/generate_benchmark.py
"""
import csv
import json
import os
import random

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TICKETS_CSV = os.path.join(DATA_DIR, "benchmark_tickets.csv")
QUERIES_JSON = os.path.join(DATA_DIR, "benchmark_queries.json")

# Structured templates: (channel, sentiment, category, text)
# Designed with realistic confounders (e.g., positive tickets mentioning
# "defective" or "billing" after great support resolution, exact error codes,
# SKU numbers, negations, and date diversity) so ranking differences matter.
NEG_BILLING = [
    "I was charged twice for order ORD-{code} and still have no refund after {days} days. Very frustrating.",
    "My card was double billed on invoice INV-{code} for the same subscription renewal.",
    "Unexpected late fee on invoice INV-{code} even though payment cleared before the due date.",
    "Recurring monthly charge of $29 keeps appearing after I cancelled my subscription last month.",
    "Charged a foreign currency conversion fee not shown anywhere during checkout on ORD-{code}.",
    "Refund for returned item SKU-{sku} still has not shown up in my bank account after {days} days.",
    "Invoice INV-{code} includes a mystery handling fee I never authorized.",
    "Billing portal failed with error ERR-{err} while trying to cancel my subscription plan.",
]

NEG_DELIVERY = [
    "Package for ORD-{code} has been stuck in 'processing' for {days} days with no tracking update.",
    "Delivery took over {days} days even though checkout promised 3-5 business days. Really disappointed.",
    "Tracking marks ORD-{code} as delivered, but I never received the package at my address.",
    "Courier dropped my parcel at the wrong building entirely despite the correct delivery address.",
    "Shipment for SKU-{sku} is delayed at customs with no clear update on the new arrival date.",
    "Delivery driver left the box in the rain; the carton was soaked and the item may be damaged.",
    "Tracking link for ORD-{code} returned ERR-{err} and never updated after leaving the warehouse.",
    "Item arrived {days} days late with a broken seal and missing packing slip.",
]

NEG_DEFECT = [
    "Unit SKU-{sku} overheats after about {mins} minutes of continuous use, seems like a defect.",
    "The switch inside SKU-{sku} feels loose and stopped working after {days} days of normal use.",
    "Connector received for ORD-{code} is missing a pin and does not fit my existing setup.",
    "Device SKU-{sku} arrived defective out of the box and does not power on at all.",
    "Product firmware crashed repeatedly with code ERR-{err} and failed within a week.",
    "Casing on SKU-{sku} arrived cracked, looks like poor packaging damaged it during shipping.",
    "Battery drains completely in under {mins} minutes on SKU-{sku}, definitely faulty hardware.",
    "Screen on SKU-{sku} flickers constantly when plugged into the adapter, appears defective.",
]

NEG_WRONG_ITEM = [
    "Received the wrong item for ORD-{code}; the box contains a different model than ordered.",
    "SKU-{sku} does not match the description on the product page at all. Requesting a refund.",
    "Ordered black version of SKU-{sku} but received a completely different model and color.",
    "Wrong product shipped on ORD-{code} — accessory is incompatible and not as described.",
]

NEG_SUPPORT = [
    "Customer support closed my ticket for ORD-{code} without resolving the issue or replying.",
    "Waited {days} days for support to answer my inquiry about ERR-{err} with no clear update.",
    "Support agent gave conflicting refund instructions and dropped the chat twice.",
]

POS_FEEDBACK = [
    "Great product SKU-{sku}, works exactly as described and shipping arrived a day early.",
    "Customer support was very responsive and resolved my billing question in under an hour.",
    "Great support team, they replaced my defective unit SKU-{sku} with no hassle within {days} days.",
    "Really happy with how quickly the replacement part was shipped after my defective report.",
    "Solid build quality on SKU-{sku}, no issues at all after two weeks of daily use.",
    "Excellent value for the price, matches the technical specifications listed for ORD-{code}.",
    "Fast shipping and careful packaging — even the fragile connector arrived in great shape.",
    "Support quickly refunded the duplicate charge on ORD-{code}. Very smooth experience.",
]

NEU_FEEDBACK = [
    "Can someone confirm whether SKU-{sku} is compatible with the 2026 adapter mount?",
    "I would like to update the shipping address on pending order ORD-{code}.",
    "Where can I download the PDF invoice for order ORD-{code}?",
    "Checking current lead time for restocking model SKU-{sku}.",
    "Is the warranty period 12 months or 24 months on SKU-{sku}?",
]


def _iso_date(rng: random.Random, day_offset: int) -> str:
    # Span 2026-08-01 .. 2026-11-08 (100 days)
    month_days = [(8, 31), (9, 30), (10, 31), (11, 30)]
    d = day_offset
    for month, length in month_days:
        if d < length:
            return f"2026-{month:02d}-{d + 1:02d}"
        d -= length
    return "2026-11-30"


def generate(seed: int = 42, total: int = 200) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    tickets: list[dict] = []

    # Plant deterministic anchor records for exact-code & distractor queries.
    anchors = [
        # Exact error/order/SKU needle-in-a-haystack targets
        ("support_ticket", "negative", "defect", "2026-10-18",
         "Device SKU-4410 threw critical boot error ERR-502 after firmware update and failed to restart."),
        ("support_ticket", "negative", "billing", "2026-10-20",
         "Checkout timed out with ERR-504 and double billed order ORD-9081 twice on my Visa card."),
        ("review", "negative", "delivery", "2026-10-22",
         "Tracking portal shows ERR-408 for package ORD-9082 and delivery is 11 days late with no update."),
        ("review", "negative", "defect", "2026-10-25",
         "Severe overheating on flagship unit SKU-7721 after 15 minutes of continuous use, smells burnt."),
        ("review", "positive", "support", "2026-10-26",
         "Great support team! They replaced my overheating defective unit SKU-7721 with no hassle in 2 days."),
        ("support_ticket", "negative", "wrong_item", "2026-10-27",
         "Order ORD-9099 shipped the wrong item — received SKU-1002 instead of SKU-4410, not as described."),
        ("support_ticket", "negative", "billing", "2026-11-01",
         "Invoice INV-7788 charged an unexpected $45 customs fee that was never disclosed at checkout."),
        ("review", "positive", "delivery", "2026-11-03",
         "Excellent shipping speed on ORD-9100 — package arrived a day early in perfect condition."),
        ("support_ticket", "negative", "delivery", "2026-11-04",
         "Courier delivered package ORD-9101 to the wrong building despite clear delivery instructions."),
        ("review", "negative", "billing", "2026-11-05",
         "Refund for returned order ORD-9102 still missing after 14 days despite confirmation email."),
        # Additional distractor sharing common words ("overheating", "unit", "billing")
        ("review", "positive", "support", "2026-10-28",
         "Really happy with customer support resolving my refund and billing question within an hour."),
        ("support_ticket", "neutral", "info", "2026-10-29",
         "Quick question: does SKU-4410 ship with a spare pin connector in the box?"),
    ]

    for idx, (channel, sentiment, category, date, text) in enumerate(anchors, start=1):
        tickets.append({
            "ticket_id": idx,
            "date": date,
            "channel": channel,
            "text": text,
            "_sentiment": sentiment,
            "_category": category,
        })

    # Fill remaining tickets up to `total` with realistic distribution.
    pools = [
        ("negative", "billing", NEG_BILLING, 0.24),
        ("negative", "delivery", NEG_DELIVERY, 0.22),
        ("negative", "defect", NEG_DEFECT, 0.20),
        ("negative", "wrong_item", NEG_WRONG_ITEM, 0.06),
        ("negative", "support", NEG_SUPPORT, 0.05),
        ("positive", "praise", POS_FEEDBACK, 0.16),
        ("neutral", "info", NEU_FEEDBACK, 0.07),
    ]
    weights = [p[3] for p in pools]
    err_codes = ["400", "403", "404", "429", "500", "503"]
    skus = ["1002", "2104", "3310", "5501", "6620", "8840"]

    next_id = len(tickets) + 1
    while len(tickets) < total:
        sentiment, category, templates, _w = rng.choices(pools, weights=weights, k=1)[0]
        template = rng.choice(templates)
        text = template.format(
            code=rng.randint(1000, 8999),
            sku=rng.choice(skus),
            err=rng.choice(err_codes),
            days=rng.randint(3, 18),
            mins=rng.randint(8, 35),
        )
        channel = "review" if sentiment == "positive" and rng.random() < 0.75 else rng.choice(
            ["review", "support_ticket"]
        )
        date = _iso_date(rng, rng.randint(0, 95))
        tickets.append({
            "ticket_id": next_id,
            "date": date,
            "channel": channel,
            "text": text,
            "_sentiment": sentiment,
            "_category": category,
        })
        next_id += 1

    # Labeled evaluation suite covering 4 distinct retrieval slices.
    queries = [
        # Slice 1: exact_code (SKU / ERR / ORD / INV tokens where vectorless BM25 shines)
        {"slice": "exact_code", "query": "ERR-502 firmware restart", "relevant_ids": [1]},
        {"slice": "exact_code", "query": "ERR-504 ORD-9081 double billed", "relevant_ids": [2]},
        {"slice": "exact_code", "query": "ERR-408 ORD-9082 tracking", "relevant_ids": [3]},
        {"slice": "exact_code", "query": "ORD-9099 wrong item SKU-1002", "relevant_ids": [6]},
        {"slice": "exact_code", "query": "INV-7788 customs fee", "relevant_ids": [7]},
        {"slice": "exact_code", "query": "ORD-9101 wrong building", "relevant_ids": [9]},
        {"slice": "exact_code", "query": "ORD-9102 refund missing 14 days", "relevant_ids": [10]},
        # Slice 2: multi_term (distinguishes and_fallback vs OR on noisy corpus)
        {"slice": "multi_term", "query": "SKU-4410 boot error restart", "relevant_ids": [1]},
        {"slice": "multi_term", "query": "SKU-7721 overheating burnt", "relevant_ids": [4]},
        {"slice": "multi_term", "query": "ORD-9081 Visa card double billed", "relevant_ids": [2]},
        {"slice": "multi_term", "query": "ORD-9082 delivery 11 days late", "relevant_ids": [3]},
        {"slice": "multi_term", "query": "ORD-9099 SKU-4410 not as described", "relevant_ids": [6]},
        {"slice": "multi_term", "query": "INV-7788 undisclosed $45 fee", "relevant_ids": [7]},
        # Slice 3: constrained (natural-language MUST constraints: channel + sentiment + date)
        {"slice": "constrained", "query": "negative reviews about overheating SKU-7721", "relevant_ids": [4]},
        {"slice": "constrained", "query": "positive reviews about SKU-7721 replacement", "relevant_ids": [5]},
        {"slice": "constrained", "query": "support tickets about wrong item after 2026-10-25", "relevant_ids": [6]},
        {"slice": "constrained", "query": "positive reviews about shipping ORD-9100", "relevant_ids": [8]},
        {"slice": "constrained", "query": "negative support tickets about invoice fee after 2026-10-31", "relevant_ids": [7]},
        {"slice": "constrained", "query": "negative reviews about refund after 2026-11-04", "relevant_ids": [10]},
        # Slice 4: category_multi (multi-relevant queries computed directly from corpus tags)
        {
            "slice": "category_multi",
            "query": "negative support tickets about billing after 2026-10-15",
            "relevant_ids": sorted(
                t["ticket_id"]
                for t in tickets
                if t["channel"] == "support_ticket"
                and t["_sentiment"] == "negative"
                and t["_category"] == "billing"
                and t["date"] >= "2026-10-15"
            )[:5],
            "all_matching_ids": sorted(
                t["ticket_id"]
                for t in tickets
                if t["channel"] == "support_ticket"
                and t["_sentiment"] == "negative"
                and t["_category"] == "billing"
                and t["date"] >= "2026-10-15"
            ),
        },
        {
            "slice": "category_multi",
            "query": "negative reviews about delivery after 2026-10-15",
            "relevant_ids": sorted(
                t["ticket_id"]
                for t in tickets
                if t["channel"] == "review"
                and t["_sentiment"] == "negative"
                and t["_category"] == "delivery"
                and t["date"] >= "2026-10-15"
            )[:5],
            "all_matching_ids": sorted(
                t["ticket_id"]
                for t in tickets
                if t["channel"] == "review"
                and t["_sentiment"] == "negative"
                and t["_category"] == "delivery"
                and t["date"] >= "2026-10-15"
            ),
        },
    ]

    # Normalize category_multi relevant_ids to use full ground-truth matching set
    for q in queries:
        if "all_matching_ids" in q:
            q["relevant_ids"] = q.pop("all_matching_ids")

    return tickets, queries


def main() -> int:
    os.makedirs(DATA_DIR, exist_ok=True)
    tickets, queries = generate(seed=42, total=200)

    with open(TICKETS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ticket_id", "date", "channel", "text"])
        for t in tickets:
            writer.writerow([t["ticket_id"], t["date"], t["channel"], t["text"]])

    with open(QUERIES_JSON, "w", encoding="utf-8") as f:
        json.dump(queries, f, indent=2)

    print(f"Wrote {len(tickets)} benchmark tickets to {TICKETS_CSV}")
    print(f"Wrote {len(queries)} labeled benchmark queries to {QUERIES_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
