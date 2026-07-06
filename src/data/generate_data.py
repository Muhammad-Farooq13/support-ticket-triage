"""
Synthetic customer support ticket dataset generator.

NOTE ON DATA PROVENANCE
------------------------
This build environment cannot reach Kaggle/HuggingFace dataset hubs, so this
module generates synthetic support tickets from original template text
(authored here, not copied from any real corpus) filled in with randomized
slots (product names, order numbers, error codes) to produce varied,
realistic-sounding tickets. Category/urgency/sentiment correlations are
grounded in how real support queues behave (e.g. outage/billing tickets skew
urgent and negative; feature requests skew low-urgency and neutral) rather
than picked arbitrarily. This is documented so it's never mistaken for a
real, sourced dataset.

Usage:
    python -m src.data.generate_data --n-tickets 6000
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)

PRODUCTS = [
    "Starter Plan",
    "Pro Plan",
    "Enterprise Plan",
    "mobile app",
    "API",
    "dashboard",
    "billing portal",
]
ERROR_CODES = ["ERR_502", "ERR_403", "ERR_TIMEOUT", "ERR_AUTH_FAIL", "ERR_SYNC"]
GREETINGS = ["Hi team,", "Hello,", "Hi there,", "To whom it may concern,", ""]
CLOSINGS = [
    "Thanks in advance.",
    "Please let me know.",
    "Looking forward to a resolution.",
    "Appreciate your help.",
    "",
]

# Each category has: base urgency distribution, base sentiment mean, template list.
# Templates use {product}, {order}, {code}, {days} placeholders filled at generation time.
# Greeting/closing are combined separately to multiply the number of unique surface forms
# without needing dozens of hand-written template variants.
CATEGORY_CONFIG = {
    "billing": {
        "weight": 0.22,
        "urgency_probs": {"low": 0.15, "medium": 0.35, "high": 0.35, "critical": 0.15},
        "sentiment_mean": -0.25,
        "templates": [
            "I was charged twice for my {product} subscription this month, order #{order}. Please refund the duplicate charge.",
            "My invoice for {product} shows an amount I don't recognize. Can someone explain this charge?",
            "I cancelled my {product} subscription {days} days ago but was still billed. This needs to be fixed.",
            "Requesting an update to my payment method for the {product} account before the next billing cycle.",
            "The discount code I applied to my {product} order #{order} didn't take effect on the final invoice.",
            "Why does my {product} invoice #{order} show a different total than the price advertised on the pricing page?",
            "I need a receipt for my {product} payment from {days} days ago for expense reporting, order #{order}.",
            "My card was declined for the {product} renewal even though it has funds available. Order reference #{order}.",
            "Can you prorate my upgrade from the old plan to {product}? I switched {days} days into the billing cycle.",
            "The annual discount for {product} wasn't applied to invoice #{order}, only the monthly rate was charged.",
        ],
    },
    "technical": {
        "weight": 0.30,
        "urgency_probs": {"low": 0.10, "medium": 0.30, "high": 0.40, "critical": 0.20},
        "sentiment_mean": -0.15,
        "templates": [
            "Getting {code} every time I try to load the {product}. This has been happening for {days} days.",
            "The {product} crashed and I lost unsaved work. Error code {code} appeared right before it happened.",
            "Integration with our system via the {product} is failing intermittently with {code}.",
            "Sync between devices on the {product} stopped working after the last update.",
            "I can't log into the {product} at all, it just spins and eventually shows {code}.",
            "The {product} is loading extremely slowly for the past {days} days, sometimes timing out with {code}.",
            "Uploaded files to the {product} keep disappearing after {code} pops up mid-upload.",
            "The search function in the {product} returns no results even for terms I know exist, error {code}.",
            "Webhook notifications from the {product} stopped arriving {days} days ago, no error shown on our end.",
            "The {product} mobile view is completely broken on the latest OS update, buttons don't respond.",
        ],
    },
    "account": {
        "weight": 0.16,
        "urgency_probs": {"low": 0.25, "medium": 0.40, "high": 0.25, "critical": 0.10},
        "sentiment_mean": -0.05,
        "templates": [
            "I need to update the email address associated with my {product} account.",
            "Can you help me transfer ownership of the {product} account to a new team member?",
            "I'm locked out of my {product} account after resetting my password {days} days ago.",
            "Please merge my two accounts under the {product} plan into one.",
            "How do I add additional seats to my {product} account for my team?",
            "I need to change the company name on file for my {product} account, order #{order}.",
            "Two-factor authentication for my {product} account stopped working {days} days ago.",
            "Can you remove a former employee's access to our {product} account?",
            "I'd like to downgrade my {product} account at the end of this billing cycle, not immediately.",
            "My {product} account shows the wrong time zone and I can't find a setting to change it.",
        ],
    },
    "feature_request": {
        "weight": 0.14,
        "urgency_probs": {"low": 0.60, "medium": 0.30, "high": 0.08, "critical": 0.02},
        "sentiment_mean": 0.20,
        "templates": [
            "It would be great if the {product} supported exporting reports directly to Excel.",
            "Any plans to add dark mode to the {product}? Would really improve daily use.",
            "Could you add a bulk-edit option to the {product} dashboard? Doing this one at a time is slow.",
            "Feature request: allow custom notification schedules in the {product}.",
            "Would love to see keyboard shortcuts added to the {product} for faster navigation.",
            "It would help if the {product} had a way to save filter presets between sessions.",
            "Could the {product} support single sign-on for our whole organization?",
            "A public API rate-limit dashboard for the {product} would be really useful for planning.",
            "Any chance of adding multi-language support to the {product} in a future release?",
            "Would it be possible to add an undo button to the {product} for accidental deletions?",
        ],
    },
    "complaint": {
        "weight": 0.18,
        "urgency_probs": {"low": 0.05, "medium": 0.20, "high": 0.40, "critical": 0.35},
        "sentiment_mean": -0.55,
        "templates": [
            "This is the third time I've contacted support about the {product} and nothing has been resolved.",
            "Extremely disappointed with the {product}. It has been broken for {days} days with no update from anyone.",
            "I've been a customer for years and the recent {product} changes have made everything worse.",
            "Your support response time on my {product} ticket has been unacceptable, going on {days} days now.",
            "Considering cancelling my {product} plan entirely after this experience. Someone needs to call me.",
            "I was promised a callback about my {product} issue {days} days ago and never heard back.",
            "The {product} outage cost us real business today and there was no status update from your team.",
            "I'm frustrated that the {product} issue I reported was closed without actually being fixed.",
            "This is unacceptable service for a {product} plan we pay a premium for.",
            "Every time I escalate a {product} issue it gets bounced between agents with no resolution.",
        ],
    },
}

URGENCY_ORDER = ["low", "medium", "high", "critical"]
URGENCY_TO_SCORE = {"low": 0, "medium": 1, "high": 2, "critical": 3}


@dataclass(frozen=True)
class GenerationConfig:
    n_tickets: int = 6000
    random_seed: int = 42


def _fill_template(template: str, rng: np.random.Generator) -> str:
    body = template.format(
        product=rng.choice(PRODUCTS),
        order=rng.integers(100000, 999999),
        code=rng.choice(ERROR_CODES),
        days=int(rng.integers(1, 14)),
    )
    greeting = rng.choice(GREETINGS)
    closing = rng.choice(CLOSINGS)
    parts = [p for p in [greeting, body, closing] if p]
    return " ".join(parts)


def generate_tickets(config: GenerationConfig) -> pd.DataFrame:
    rng = np.random.default_rng(config.random_seed)
    categories = list(CATEGORY_CONFIG.keys())
    weights = np.array([CATEGORY_CONFIG[c]["weight"] for c in categories])
    weights = weights / weights.sum()

    rows = []
    for i in range(config.n_tickets):
        category = rng.choice(categories, p=weights)
        cfg = CATEGORY_CONFIG[category]

        urgency_labels = list(cfg["urgency_probs"].keys())
        urgency_p = np.array(list(cfg["urgency_probs"].values()))
        urgency = rng.choice(urgency_labels, p=urgency_p)

        template = rng.choice(cfg["templates"])
        text = _fill_template(template, rng)

        # Sentiment: category base mean, shifted further negative for higher urgency, plus noise
        urgency_shift = -0.12 * URGENCY_TO_SCORE[urgency]
        sentiment = np.clip(rng.normal(cfg["sentiment_mean"] + urgency_shift, 0.15), -1.0, 1.0)

        rows.append(
            {
                "ticket_id": f"TCK{i:06d}",
                "text": text,
                "category": category,
                "urgency": urgency,
                "sentiment_score": round(float(sentiment), 3),
                "char_length": len(text),
            }
        )

    df = pd.DataFrame(rows)
    logger.info(
        "Generated %d tickets. Category distribution:\n%s",
        len(df),
        df["category"].value_counts(normalize=True).round(3).to_string(),
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic support ticket dataset")
    parser.add_argument("--n-tickets", type=int, default=6000)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="data/raw/tickets.csv")
    args = parser.parse_args()

    config = GenerationConfig(n_tickets=args.n_tickets, random_seed=args.random_seed)
    df = generate_tickets(config)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(
        "Saved dataset to %s (%.2f MB)",
        output_path,
        output_path.stat().st_size / (1024 * 1024),
    )


if __name__ == "__main__":
    main()
