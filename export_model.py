from pathlib import Path

import joblib
import pandas as pd

from agents.workflow import (
    context,
    FEATURES,
    split_agent,
    training_agent,
    evaluation_agent,
    reporting_agent,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

# Create a directory for the trained model
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load the existing processed dataset
# This bypasses the PostgreSQL dependency
df = pd.read_csv(
    ROOT / "data/processed/model_features.csv"
)

# Store the data in the existing workflow context
context["data"] = df

# Initialize workflow state
state = {
    "status": "data loaded",
    "rows": len(df),
}

# Reuse the existing agents
state = split_agent(state)
state = training_agent(state)
state = evaluation_agent(state)
state = reporting_agent(state)

# Export the trained model, including preprocessing
joblib.dump(
    {
        "model": context["model"],
        "features": FEATURES,
    },
    MODEL_DIR / "reorder_model.joblib",
)

print("\nModel exported successfully!")
print(state)