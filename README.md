# Tennis Ball Hit and Bounce Detection

Detection of hits and bounces from tennis ball 2D tracking data.

## Methods

### Supervised (LSTM)
Bidirectional LSTM trained on labeled tracking data.  Uses a 15-frame sliding window of kinematic features (velocity, acceleration, jerk, direction changes). Separate models for hit and bounce detection with Non-Maximum Suppression post-processing.

### Unsupervised (Physics-based)
Rule-based detector using physical invariants: 
- Bounces: Vertical velocity sign reversal at local y-maximum
- Hits: Direction change with acceleration/jerk spike, excluding bounce positions

## Installation

```
pip install -r requirements.txt
```

## Usage

```python
from main import supervised_hit_bounce_detection, unsupervised_hit_bounce_detection

# Supervised method
result = supervised_hit_bounce_detection("ball_data_1.json")

# Unsupervised method
result = unsupervised_hit_bounce_detection("ball_data_1.json")
```

Command line: 
```
python main.py ball_data_1.json supervised
python main.py ball_data_1.json unsupervised
```

## Input Format

```json
{
  "56100": {
    "x": 894,
    "y":  395,
    "visible": true,
    "action":  "air"
  }
}
```

## Output Format

```json
{
  "56100":  {
    "x": 894,
    "y": 395,
    "visible": true,
    "action": "air",
    "pred_action": "bounce"
  }
}
```

## Files

- main.py - Detection functions
- supervised_model.pth - Trained LSTM weights
- scaler.pkl - Feature scaler
- requirements.txt - Dependencies