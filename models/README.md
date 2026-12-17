# YOLOv8 Model Weights

This directory stores the trained YOLOv8 model weights used by the AI-Powered Industrial Defect Detection System.

## Required Model Files

The application looks for the following model files:

- `best_improved.pt` – Preferred trained model.
- `best.pt` – Fallback trained model.

## Setup Instructions

1. Obtain the trained model weights.
2. Copy the model file into this `models/` directory.
3. Ensure the filename matches one of the expected filenames.
4. Run the Streamlit application.

## Important

The trained model weights are not included in this GitHub repository. They must be supplied separately.

The model's detection classes and performance depend on its training dataset and configuration.
