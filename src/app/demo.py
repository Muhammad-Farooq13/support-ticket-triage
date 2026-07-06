"""
Gradio app for interactive support ticket triage.

Run:
    python -m src.app.demo
"""

from __future__ import annotations

import json
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

from src.features.build_features import add_auxiliary_features
from src.models.train import build_design_matrix

ARTIFACT_DIR = Path("models_store")

_state: dict = {}


def load_artifacts() -> None:
    _state["category_model"] = joblib.load(ARTIFACT_DIR / "category_model.joblib")
    _state["urgency_model"] = joblib.load(ARTIFACT_DIR / "urgency_model.joblib")
    _state["vectorizer"] = joblib.load(ARTIFACT_DIR / "tfidf_vectorizer.joblib")
    _state["scaler"] = joblib.load(ARTIFACT_DIR / "aux_scaler.joblib")
    with open(ARTIFACT_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        _state["metadata"] = json.load(f)


def classify_ticket(text: str) -> tuple[str, str, str]:
    if not text or not text.strip():
        return "—", "—", "Enter some ticket text above."

    row = pd.DataFrame([{"text": text}])
    row = add_auxiliary_features(row)

    X = build_design_matrix(_state["vectorizer"], _state["scaler"], row, fit=False)

    category_pred = _state["category_model"].predict(X)[0]
    urgency_pred = _state["urgency_model"].predict(X)[0]

    urgency_emoji = {"low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"}
    urgency_display = f"{urgency_emoji.get(urgency_pred, '')} {urgency_pred.upper()}"

    detail_lines = [
        f"**Predicted category:** {category_pred}",
        f"**Predicted urgency:** {urgency_display}",
        "",
        f"Auxiliary signals detected: {row['word_count'].iloc[0]} words, "
        f"{row['exclamation_count'].iloc[0]} exclamation marks, "
        f"{'contains an error code' if row['has_error_code'].iloc[0] else 'no error code'}, "
        f"{'contains an order number' if row['has_order_number'].iloc[0] else 'no order number'}.",
    ]
    return category_pred, urgency_display, "\n\n".join(detail_lines)


EXAMPLES = [
    "I was charged twice for my Pro Plan subscription this month, order #482910. Please refund the duplicate charge.",
    "This is the third time I've contacted support about the API and nothing has been resolved. Considering cancelling entirely.",
    "It would be great if the dashboard supported exporting reports directly to Excel.",
    "Getting ERR_502 every time I try to load the mobile app. This has been happening for 5 days.",
    "Can you help me transfer ownership of the Enterprise Plan account to a new team member?",
]


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Support Ticket Triage") as demo:
        gr.Markdown(
            "# 🎫 Support Ticket Triage\n"
            "Classify incoming support tickets by **category** and **urgency** automatically. "
            "Trained on synthetic ticket data — see the README for details and honest performance caveats."
        )
        with gr.Row():
            with gr.Column():
                text_input = gr.Textbox(
                    label="Ticket text",
                    placeholder="Paste or type a support ticket here...",
                    lines=5,
                )
                submit_btn = gr.Button("Classify", variant="primary")
                gr.Examples(examples=EXAMPLES, inputs=text_input, label="Try an example")
            with gr.Column():
                category_output = gr.Textbox(label="Predicted Category")
                urgency_output = gr.Textbox(label="Predicted Urgency")
                detail_output = gr.Markdown(label="Details")

        submit_btn.click(
            fn=classify_ticket,
            inputs=text_input,
            outputs=[category_output, urgency_output, detail_output],
        )
        text_input.submit(
            fn=classify_ticket,
            inputs=text_input,
            outputs=[category_output, urgency_output, detail_output],
        )

        if "metadata" in _state:
            with gr.Accordion("Model performance (held-out test set)", open=False):
                gr.JSON(_state["metadata"]["tasks"])

    return demo


def main() -> None:
    load_artifacts()
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
