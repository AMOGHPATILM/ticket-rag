"""
Deterministic generator for a scaled customer-support benchmark corpus and
labeled multi-slice query suite.

Leaves the 30-row demo dataset (data/tickets.csv) untouched so existing unit
tests keep their exact expectations.

Usage:
    python3 scripts/generate_benchmark.py                      # 5,000 tickets, 80 queries
    python3 scripts/generate_benchmark.py --total 10000 --seed 7
"""
import argparse
import csv
import json
import os
import random

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
TICKETS_CSV = os.path.join(DATA_DIR, "benchmark_tickets.csv")
QUERIES_JSON = os.path.join(DATA_DIR, "benchmark_queries.json")

NEG_BILLING = [
    "I was charged twice for order ORD-{code} and still have no refund after {days} days. Very frustrating.",
    "My card was double billed on invoice INV-{code} for the same subscription renewal.",
    "Unexpected late fee of ${amt} on invoice INV-{code} even though payment cleared before the due date.",
    "Recurring monthly charge of ${amt} keeps appearing after I cancelled my subscription last month.",
    "Charged a foreign currency conversion fee of ${amt} not shown anywhere during checkout on ORD-{code}.",
    "Refund for returned item SKU-{sku} still has not shown up in my bank account after {days} days.",
    "Invoice INV-{code} includes a mystery handling fee of ${amt} I never authorized.",
    "Billing portal failed with error ERR-{err} while trying to cancel my subscription plan.",
    "Auto-renewal billed my old debit card for ORD-{code} without sending any advance reminder email.",
    "Promotional discount code failed at checkout and my account was overcharged by ${amt} on INV-{code}.",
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
    "Express shipping paid extra for ORD-{code}, yet the carrier missed the delivery window twice.",
    "Warehouse split order ORD-{code} and only half of the parcel ever showed up.",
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
    "Power button jammed on SKU-{sku} after only {days} days and will no longer click.",
    "Motor inside SKU-{sku} makes a loud grinding noise and shuts down under moderate load.",
]

NEG_WRONG_ITEM = [
    "Received the wrong item for ORD-{code}; the box contains a different model than ordered.",
    "SKU-{sku} does not match the description on the product page at all. Requesting a refund.",
    "Ordered black version of SKU-{sku} but received a completely different model and color.",
    "Wrong product shipped on ORD-{code} — accessory is incompatible and not as described.",
    "Box label said SKU-{sku} but the actual unit inside belongs to an older generation.",
]

NEG_SUPPORT = [
    "Customer support closed my ticket for ORD-{code} without resolving the issue or replying.",
    "Waited {days} days for support to answer my inquiry about ERR-{err} with no clear update.",
    "Support agent gave conflicting refund instructions and dropped the chat twice.",
    "Escalation team promised a callback within 24 hours on ORD-{code} and never reached out.",
]

# Realistic confounders: praise tickets sharing topic words ("defective", "refund", "billing", "late")
POS_FEEDBACK = [
    "Great product SKU-{sku}, works exactly as described and shipping arrived a day early.",
    "Customer support was very responsive and resolved my billing question in under an hour.",
    "Great support team, they replaced my defective unit SKU-{sku} with no hassle within {days} days.",
    "Really happy with how quickly the replacement part was shipped after my defective report.",
    "Solid build quality on SKU-{sku}, no issues at all after two weeks of daily use.",
    "Excellent value for the price, matches the technical specifications listed for ORD-{code}.",
    "Fast shipping and careful packaging — even the fragile connector arrived in great shape.",
    "Support quickly refunded the duplicate charge on ORD-{code}. Very smooth experience.",
    "Even though my first order was delayed, support resolved the delivery issue fast. Great team!",
    "No overheating, no noise, responsive controls on SKU-{sku}. Really happy with this upgrade.",
]

NEU_FEEDBACK = [
    "Can someone confirm whether SKU-{sku} is compatible with the 2026 adapter mount?",
    "I would like to update the shipping address on pending order ORD-{code}.",
    "Where can I download the PDF invoice for order ORD-{code}?",
    "Checking current lead time for restocking model SKU-{sku}.",
    "Is the warranty period 12 months or 24 months on SKU-{sku}?",
    "Looking for the firmware release notes covering SKU-{sku} version 2.4.",
]


def _iso_date(day_offset: int) -> str:
    """Map day offset 0..353 into 2026-01-01 .. 2026-12-20."""
    month_days = [
        (1, 31), (2, 28), (3, 31), (4, 30), (5, 31), (6, 30),
        (7, 31), (8, 31), (9, 30), (10, 31), (11, 30), (12, 20),
    ]
    d = day_offset % sum(length for _, length in month_days)
    for month, length in month_days:
        if d < length:
            return f"2026-{month:02d}-{d + 1:02d}"
        d -= length
    return "2026-12-20"


def _build_anchors() -> list[tuple[str, str, str, str, str]]:
    """Plant 30 unique needle records + lookalike distractors across all slices."""
    return [
        # --- 15 exact_code targets (IDs 1..15) ---
        ("support_ticket", "negative", "defect", "2026-10-18",
         "Device SKU-4410 threw critical boot error ERR-502 after firmware update and failed to restart."),
        ("support_ticket", "negative", "billing", "2026-10-20",
         "Checkout timed out with ERR-504 and double billed order ORD-9081 on my Visa card."),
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
        ("support_ticket", "negative", "defect", "2026-11-08",
         "Module SKU-8891 triggers thermal shutdown code ERR-611 during heavy rendering tasks."),
        ("support_ticket", "negative", "billing", "2026-11-10",
         "Subscription invoice INV-8842 billed annual enterprise tier twice causing overdraft fee."),
        ("review", "negative", "delivery", "2026-11-12",
         "Parcel ORD-9205 held in customs clearance hub with status ERR-702 for nine straight days."),
        ("support_ticket", "negative", "wrong_item", "2026-11-14",
         "Shipment ORD-9210 contained metric bracket SKU-9930 instead of imperial mount SKU-9931."),
        ("support_ticket", "negative", "support", "2026-11-16",
         "Ticket escalation for ERR-815 on ORD-9222 has received zero reply from support for 12 days."),

        # --- Lookalike / near-miss distractors (IDs 16..20) ---
        ("support_ticket", "neutral", "info", "2026-10-19",
         "Question about SKU-44101 accessory bundle and error reference ERR-5020 in the user manual."),
        ("review", "positive", "support", "2026-10-28",
         "Really happy with customer support resolving my refund and billing question within an hour."),
        ("review", "positive", "praise", "2026-11-02",
         "Zero overheating on unit SKU-7721 after running benchmarks all afternoon — great hardware!"),
        ("support_ticket", "neutral", "info", "2026-10-29",
         "Quick question: does SKU-4410 ship with a spare pin connector in the box?"),
        ("review", "positive", "support", "2026-11-11",
         "Support answered my invoice INV-8842 inquiry promptly and explained the receipt layout."),

        # --- Distinct paraphrase targets (IDs 21..30): wording deliberately differs from query ---
        ("review", "negative", "defect", "2026-09-05",
         "The aluminum enclosure gets scorching hot after twenty minutes and forces a safety shutoff."),
        ("support_ticket", "negative", "billing", "2026-09-09",
         "Two identical debit transactions appeared on my bank statement for the same Saturday purchase."),
        ("review", "negative", "delivery", "2026-09-12",
         "The cardboard box was drenched on my porch during the thunderstorm and water leaked inside."),
        ("support_ticket", "negative", "defect", "2026-09-15",
         "Pressing the main toggle produces zero LED light, zero fan spin, completely dead on arrival."),
        ("review", "negative", "billing", "2026-09-18",
         "Still waiting for the reversed payment to land back in my checking account three weeks post-return."),
        ("support_ticket", "negative", "delivery", "2026-09-21",
         "The courier marked the drop complete at the lobby desk, yet nobody in my office ever saw it."),
        ("review", "negative", "billing", "2026-09-24",
         "Membership kept taking monthly dues after I closed my online account back in August."),
        ("support_ticket", "negative", "wrong_item", "2026-09-27",
         "Color and form factor inside the sealed carton bear zero resemblance to the catalog photos."),
        ("review", "negative", "defect", "2026-10-02",
         "Internal hinge rattles freely and snaps out of alignment whenever I lift the lid."),
        ("support_ticket", "negative", "support", "2026-10-06",
         "Each chat representative told me a different policy and abruptly ended our conversation."),
    ]


def _build_queries(tickets: list[dict]) -> list[dict]:
    """Construct 80 labeled evaluation queries across 6 distinct slices."""
    queries: list[dict] = []

    # 1. exact_code (15 queries): SKU/ERR/ORD/INV exact tokens among 5,000 rows + lookalikes
    exact_cases = [
        ("ERR-502 firmware restart", [1]),
        ("ERR-504 ORD-9081 double billed", [2]),
        ("ERR-408 ORD-9082 tracking", [3]),
        ("SKU-7721 burnt continuous use", [4]),
        ("ORD-9099 wrong item SKU-1002", [6]),
        ("INV-7788 customs fee", [7]),
        ("ORD-9100 arrived day early", [8]),
        ("ORD-9101 wrong building", [9]),
        ("ORD-9102 refund missing 14 days", [10]),
        ("ERR-611 SKU-8891 thermal shutdown", [11]),
        ("INV-8842 overdraft annual enterprise", [12]),
        ("ERR-702 ORD-9205 customs clearance", [13]),
        ("ORD-9210 SKU-9930 imperial mount", [14]),
        ("ERR-815 ORD-9222 escalation reply", [15]),
        ("SKU-44101 manual ERR-5020", [16]),
    ]
    for q, ids in exact_cases:
        queries.append({"slice": "exact_code", "query": q, "relevant_ids": ids})

    # 2. multi_term (15 queries): specific multi-word combinations where AND > OR
    multi_cases = [
        ("SKU-4410 boot error restart", [1]),
        ("ORD-9081 Visa card double billed", [2]),
        ("ORD-9082 delivery 11 days late", [3]),
        ("flagship unit SKU-7721 continuous use", [4]),
        ("replaced overheating defective unit SKU-7721", [5]),
        ("ORD-9099 SKU-4410 not as described", [6]),
        ("INV-7788 unexpected $45 customs", [7]),
        ("ORD-9100 shipping speed perfect condition", [8]),
        ("ORD-9101 courier clear delivery instructions", [9]),
        ("ORD-9102 returned confirmation email missing", [10]),
        ("SKU-8891 heavy rendering thermal shutdown", [11]),
        ("INV-8842 subscription billed twice overdraft", [12]),
        ("ORD-9205 parcel nine straight days customs", [13]),
        ("SKU-9931 metric bracket imperial mount", [14]),
        ("ORD-9222 zero reply 12 days support", [15]),
    ]
    for q, ids in multi_cases:
        queries.append({"slice": "multi_term", "query": q, "relevant_ids": ids})

    # 3. constrained (15 queries): natural-language MUST constraints (channel/sentiment/date)
    constrained_cases = [
        ("negative reviews about overheating SKU-7721", [4]),
        ("positive reviews about SKU-7721 replacement", [5]),
        ("positive reviews about zero overheating SKU-7721", [18]),
        ("support tickets about wrong item ORD-9099 after 2026-10-25", [6]),
        ("positive reviews about shipping ORD-9100 after 2026-11-01", [8]),
        ("negative support tickets about invoice INV-7788 after 2026-10-31", [7]),
        ("negative reviews about refund ORD-9102 after 2026-11-04", [10]),
        ("negative support tickets about courier ORD-9101 after 2026-11-01", [9]),
        ("negative support tickets about thermal shutdown SKU-8891 after 2026-11-05", [11]),
        ("negative support tickets about overdraft INV-8842 after 2026-11-09", [12]),
        ("positive reviews about invoice INV-8842 after 2026-11-09", [20]),
        ("negative reviews about customs ERR-702 after 2026-11-10", [13]),
        ("negative support tickets about bracket SKU-9930 after 2026-11-12", [14]),
        ("negative support tickets about escalation ERR-815 after 2026-11-14", [15]),
        ("neutral support tickets about spare pin connector SKU-4410", [19]),
    ]
    for q, ids in constrained_cases:
        queries.append({"slice": "constrained", "query": q, "relevant_ids": ids})

    # 4. paraphrase (15 queries): low lexical overlap — exposes BM25 ceiling honestly
    paraphrase_cases = [
        ("device gets way too hot and turns off", [21]),
        ("charged twice on my bank account same day", [22]),
        ("package soaked in storm rain", [23]),
        ("arrived broken will not turn on", [24]),
        ("refund money never arrived back", [25]),
        ("delivery says arrived but missing", [26]),
        ("billed every month after canceling subscription", [27]),
        ("wrong product does not look like website photo", [28]),
        ("broken hinge loose lid", [29]),
        ("customer service gave contradictory answers", [30]),
        ("aluminum case scorching hot safety shutoff", [21]),
        ("duplicate debit bank statement Saturday", [22]),
        ("drenched cardboard box thunderstorm water", [23]),
        ("dead on arrival zero fan spin LED", [24]),
        ("reversed payment checking account three weeks", [25]),
    ]
    for q, ids in paraphrase_cases:
        queries.append({"slice": "paraphrase", "query": q, "relevant_ids": ids})

    # 5. category_multi (10 queries): multi-document category+constraint queries
    cat_specs = [
        ("negative support tickets about billing after 2026-10-15", "support_ticket", "negative", "billing", "2026-10-15", "2026-12-31"),
        ("negative reviews about delivery after 2026-10-15", "review", "negative", "delivery", "2026-10-15", "2026-12-31"),
        ("negative reviews about defect after 2026-09-01", "review", "negative", "defect", "2026-09-01", "2026-12-31"),
        ("negative support tickets about delivery between 2026-08-01 and 2026-10-01", "support_ticket", "negative", "delivery", "2026-08-01", "2026-10-01"),
        ("negative support tickets about billing between 2026-06-01 and 2026-08-01", "support_ticket", "negative", "billing", "2026-06-01", "2026-08-01"),
        ("negative reviews about billing after 2026-11-01", "review", "negative", "billing", "2026-11-01", "2026-12-31"),
        ("negative support tickets about defect after 2026-10-01", "support_ticket", "negative", "defect", "2026-10-01", "2026-12-31"),
        ("negative reviews about wrong item after 2026-09-01", "review", "negative", "wrong_item", "2026-09-01", "2026-12-31"),
        ("negative support tickets about support after 2026-09-01", "support_ticket", "negative", "support", "2026-09-01", "2026-12-31"),
        ("positive reviews about support after 2026-09-01", "review", "positive", "praise", "2026-09-01", "2026-12-31"),
    ]
    for q_text, ch, sent, cat, lo, hi in cat_specs:
        if cat == "praise":
            rel = sorted(
                t["ticket_id"]
                for t in tickets
                if t["channel"] == ch
                and t["_sentiment"] == sent
                and lo <= t["date"] <= hi
                and "support" in t["text"].lower()
            )
        else:
            rel = sorted(
                t["ticket_id"]
                for t in tickets
                if t["channel"] == ch
                and t["_sentiment"] == sent
                and t["_category"] == cat
                and lo <= t["date"] <= hi
            )
        queries.append({"slice": "category_multi", "query": q_text, "relevant_ids": rel})

    # 6. unanswerable (10 queries): nonexistent codes/topics -> test empty/zero-hit precision
    unanswerable_cases = [
        "ERR-99999 quantum flux failure",
        "SKU-ZZZ999 holographic display",
        "ORD-000000 teleportation delay",
        "INV-999999 cryptocurrency payroll",
        "helicopter landing pad warranty",
        "titanium submarine propeller crack",
        "mars colony shipping tariff",
        "biometric retina scanner login",
        "nuclear battery overheating recall",
        "espresso machine milk frother clog",
    ]
    for q in unanswerable_cases:
        queries.append({"slice": "unanswerable", "query": q, "relevant_ids": []})

    return queries


def generate(seed: int = 42, total: int = 5000) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    tickets: list[dict] = []

    for idx, (channel, sentiment, category, date, text) in enumerate(_build_anchors(), start=1):
        tickets.append({
            "ticket_id": idx,
            "date": date,
            "channel": channel,
            "text": text,
            "_sentiment": sentiment,
            "_category": category,
        })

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
    err_codes = ["400", "403", "404", "429", "500", "503", "5020", "5040"]
    skus = ["1002", "2104", "3310", "5501", "6620", "8840", "44101", "77210"]

    next_id = len(tickets) + 1
    while len(tickets) < total:
        sentiment, category, templates, _w = rng.choices(pools, weights=weights, k=1)[0]
        template = rng.choice(templates)
        text = template.format(
            code=rng.randint(1000, 8999),
            sku=rng.choice(skus),
            err=rng.choice(err_codes),
            days=rng.randint(3, 21),
            mins=rng.randint(8, 45),
            amt=rng.randint(12, 149),
        )
        # Keep realistic near-duplicates & slightly varied phrasing
        channel = "review" if sentiment == "positive" and rng.random() < 0.75 else rng.choice(
            ["review", "support_ticket"]
        )
        date = _iso_date(rng.randint(0, 353))
        tickets.append({
            "ticket_id": next_id,
            "date": date,
            "channel": channel,
            "text": text,
            "_sentiment": sentiment,
            "_category": category,
        })
        next_id += 1

    queries = _build_queries(tickets)
    return tickets, queries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate scaled ticket benchmark corpus and queries.")
    parser.add_argument("--total", type=int, default=5000, help="Total tickets to generate (default: 5000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args(argv)

    os.makedirs(DATA_DIR, exist_ok=True)
    tickets, queries = generate(seed=args.seed, total=args.total)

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
