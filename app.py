from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import gradio as gr
import plotly.graph_objects as go

# PATHS

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_models"

# LOAD SAVED MODELS

def get_models():
    """Find all saved .pkl model files."""
    if not MODEL_DIR.exists():
        return []

    return sorted(
        [file.name for file in MODEL_DIR.glob("*.pkl")],
        key=str.lower
    )


def load_saved_results(filename):
    """Load a saved model/results dictionary."""
    path = MODEL_DIR / filename

    # Only load pickle files you trust.
    with open(path, "rb") as file:
        return pickle.load(file)

# DATA HELPERS

def to_series(values, dates=None):
    """Convert saved values to a pandas Series."""
    if isinstance(values, pd.Series):
        result = values.copy()
    else:
        result = pd.Series(np.asarray(values).reshape(-1))

    if dates is not None and len(dates) == len(result):
        result.index = pd.to_datetime(dates, errors="coerce")

    return result


def safe_float(value):
    """Format a metric value safely."""
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)

# INTERACTIVE PLOT

def make_interactive_plot(data, model_type):
    fig = go.Figure()

    parameter = data.get("parameter", "Air quality").upper()

    if model_type == "sarimax":
        train = to_series(data["y_train"])
        test = to_series(data["y_test"])
        predictions = np.asarray(data["y_pred"]).reshape(-1)

    elif model_type == "xgboost":
        train = to_series(
            data["y_train"],
            data["train_datetime"]
        )
        test = to_series(
            data["y_test"],
            data["test_datetime"]
        )
        predictions = np.asarray(data["y_pred"]).reshape(-1)

    else:  # Persistence
        train = to_series(
            data["train"],
            data.get("train_dates")
        )
        test = to_series(
            data["test"],
            data.get("test_dates")
        )
        predictions = np.asarray(
            data["predictions"]
        ).reshape(-1)

    # Align prediction dates with test data
    prediction_length = min(len(test), len(predictions))
    prediction_dates = test.index[:prediction_length]
    prediction_values = predictions[:prediction_length]

    # Training data
    fig.add_trace(go.Scatter(
        x=train.index,
        y=train.values,
        mode="lines",
        name="Training data",
        line=dict(color="#2563eb", width=1.5),
        hovertemplate=(
            "Date: %{x}<br>"
            "Training value: %{y:.4f}"
            "<extra></extra>"
        )
    ))

    # Actual test data
    fig.add_trace(go.Scatter(
        x=test.index,
        y=test.values,
        mode="lines",
        name="Actual values",
        line=dict(color="#16a34a", width=2),
        hovertemplate=(
            "Date: %{x}<br>"
            "Actual value: %{y:.4f}"
            "<extra></extra>"
        )
    ))

    # Predicted test data
    fig.add_trace(go.Scatter(
        x=prediction_dates,
        y=prediction_values,
        mode="lines",
        name="Predictions",
        line=dict(color="#dc2626", width=2, dash="dash"),
        hovertemplate=(
            "Date: %{x}<br>"
            "Predicted value: %{y:.4f}"
            "<extra></extra>"
        )
    ))

    fig.update_layout(
        title=f"{parameter} — Actual vs Predicted ({model_type.upper()})",
        xaxis_title="Date and time",
        yaxis_title="Pollutant concentration",
        template="plotly_white",
        height=650,
        hovermode="x unified",
        dragmode="zoom",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        margin=dict(l=60, r=30, t=100, b=80)
    )

    fig.update_xaxes(
        rangeslider=dict(visible=True),
        showspikes=True,
        spikemode="across",
        spikesnap="cursor"
    )

    fig.update_yaxes(
        showspikes=True,
        spikemode="across"
    )

    return fig

# MODEL DETAILS

def format_model_details(filename, data, model_type):
    metrics = data.get("metrics", {})

    lines = [
        f"Model file: {filename}",
        f"Model type: {model_type.upper()}",
        f"Pollutant: {str(data.get('parameter', 'Unknown')).upper()}",
        "",
        "Evaluation metrics:"
    ]

    if metrics:
        for name, value in metrics.items():
            lines.append(f"{name}: {safe_float(value)}")
    else:
        lines.append("No saved evaluation metrics.")

    if model_type == "sarimax":
        if "order" in data:
            lines.append(f"\nARIMA order: {data['order']}")

        if "seasonal_order" in data:
            lines.append(
                f"Seasonal order: {data['seasonal_order']}"
            )

        if "frequency" in data:
            lines.append(f"Frequency: {data['frequency']}")

    elif model_type == "xgboost":
        lines.append("\nForecast method: XGBoost Regression")

        if "lags" in data:
            lines.append(f"Lags: {data['lags']}")

        if "feature_cols" in data:
            lines.append(
                f"Features: {', '.join(data['feature_cols'])}"
            )

    else:
        lines.append(
            "\nForecast method: Persistence Forecast"
        )

    return "\n".join(lines)

# DISPLAY SELECTED MODEL

def show_model(filename):
    if not filename:
        return None, "No saved models found. Check the saved_models folder."

    path = MODEL_DIR / filename

    if not path.is_file() or path.suffix.lower() != ".pkl":
        return None, "Invalid model selection."

    try:
        data = load_saved_results(filename)

        # Identify XGBoost
        if (
            data.get("model_name", "").lower() == "xgboost"
            and all(
                key in data
                for key in (
                    "y_train",
                    "y_test",
                    "y_pred",
                    "train_datetime",
                    "test_datetime"
                )
            )
        ):
            model_type = "xgboost"

        # Identify SARIMAX
        elif all(
            key in data
            for key in ("y_train", "y_test", "y_pred")
        ):
            model_type = "sarimax"

        # Identify Persistence
        elif all(
            key in data
            for key in ("train", "test", "predictions")
        ):
            model_type = "persistence"

        else:
            return None, (
                "Unsupported .pkl format.\n"
                "Expected SARIMAX, XGBoost or Persistence results."
            )

        fig = make_interactive_plot(data, model_type)

        details = format_model_details(
            filename, data, model_type
        )

        return fig, details

    except Exception as error:
        return None, f"Could not load model:\n{error}"

# REFRESH MODEL LIST

def refresh_models():
    models = get_models()

    if not models:
        return gr.update(
            choices=[],
            value=None
        ), None, (
            f"No .pkl files found in:\n{MODEL_DIR}\n\n"
            "Save your trained models in the saved_models folder."
        )

    return gr.update(
        choices=models,
        value=models[0]
    ), *show_model(models[0])


# GRADIO INTERFACE

initial_models = get_models()

with gr.Blocks(title="Air Quality Model Viewer") as demo:
    gr.Markdown(
        """
        # Air Quality Forecast Viewer

        Explore your saved SARIMAX and Persistence models.

        **Graph controls**
        - Hover over a line to inspect dates and values.
        - Drag on the graph to zoom into a period.
        - Use the date range slider below the graph.
        - Double-click the graph to reset the zoom.
        - Use the toolbar to pan, zoom, or download the graph.
        """
    )

    with gr.Row():
        model_dropdown = gr.Dropdown(
            choices=initial_models,
            value=initial_models[0] if initial_models else None,
            label="Select a saved model",
            interactive=True
        )

        refresh_button = gr.Button("Refresh models")

    graph = gr.Plot(
        label="Interactive forecast graph"
    )

    details = gr.Textbox(
        label="Model details and evaluation metrics",
        lines=9,
        interactive=False
    )

    show_button = gr.Button(
        "Show graph",
        variant="primary"
    )

    show_button.click(
        fn=show_model,
        inputs=model_dropdown,
        outputs=[graph, details]
    )

    model_dropdown.change(
        fn=show_model,
        inputs=model_dropdown,
        outputs=[graph, details]
    )

    refresh_button.click(
        fn=refresh_models,
        inputs=[],
        outputs=[model_dropdown, graph, details]
    )

    # Display the first model automatically.
    demo.load(
        fn=show_model,
        inputs=model_dropdown,
        outputs=[graph, details]
    )

if __name__ == "__main__":
    demo.launch(share=True)