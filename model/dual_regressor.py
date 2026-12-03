import numpy as np


class DualRegressor:
    """
    Combine independent Drive and Tone regressors
    into a single prediction interface.
    """

    def __init__(self, drive_model, tone_model):

        self.drive_model = drive_model
        self.tone_model = tone_model

    def predict(self, X):

        drive = self.drive_model.predict(X)
        tone = self.tone_model.predict(X)

        predictions = np.column_stack([
            drive,
            tone,
        ])

        return np.clip(predictions, 0.0, 1.0)
    

class HybridRegressor:
    """
    Combine selected outputs from two multi-output
    Random Forest regressors.
    """

    def __init__(self, drive_model, tone_model):

        self.drive_model = drive_model
        self.tone_model = tone_model

    def predict(self, X):

        drive_predictions = self.drive_model.predict(X)
        tone_predictions = self.tone_model.predict(X)

        drive = drive_predictions[:, 0]
        tone = tone_predictions[:, 1]

        predictions = np.column_stack([
            drive,
            tone,
        ])

        return np.clip(predictions, 0.0, 1.0)