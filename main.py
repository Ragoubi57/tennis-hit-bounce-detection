"""
Tennis Ball Hit and Bounce Detection

Two detection methods:
1. unsupervised_hit_bounce_detection - Physics-based approach
2. supervised_hit_bounce_detection - LSTM-based approach
"""

import json
import pickle
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import savgol_filter
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths (assumes model/scaler are in the same directory as this script)
# If running in a notebook, replace __file__ with os.getcwd() or hardcode paths
try:
    BASE_DIR = Path(__file__).parent
except NameError:
    BASE_DIR = Path(".")

MODEL_PATH = BASE_DIR / 'supervised_model.pth'
SCALER_PATH = BASE_DIR / 'scaler.pkl'


# =============================================================================
# Preprocessing
# =============================================================================

def load_ball_data(json_input):
    """Load ball data from JSON file path or dictionary."""
    if isinstance(json_input, (str, Path)):
        with open(json_input, 'r') as f:
            data = json.load(f)
    else: 
        data = json_input
    
    records = []
    for frame_num, values in data.items():
        records.append({
            'frame': int(frame_num),
            'x': values.get('x'),
            'y': values.get('y'),
            'visible': values.get('visible', True),
            'action': values.get('action', 'air')
        })
    
    df = pd.DataFrame(records).sort_values('frame').reset_index(drop=True)
    return df


def preprocess_trajectory(df, interp_threshold=5, window_length=7, polyorder=2):
    """Preprocess trajectory with interpolation and Savitzky-Golay filtering."""
    df = df.copy()
    
    visible_mask = df['visible'].values.astype(bool)
    x_vals = df['x'].values.astype(float)
    y_vals = df['y'].values.astype(float)
    
    x_interp = x_vals.copy()
    y_interp = y_vals.copy()
    
    # Interpolate short gaps
    i = 0
    while i < len(visible_mask):
        if not visible_mask[i]:
            gap_start = i
            while i < len(visible_mask) and not visible_mask[i]:
                i += 1
            gap_end = i
            gap_length = gap_end - gap_start
            
            if gap_length <= interp_threshold: 
                if gap_start > 0 and gap_end < len(visible_mask):
                    for j in range(gap_start, gap_end):
                        alpha = (j - gap_start + 1) / (gap_length + 1)
                        x_interp[j] = x_vals[gap_start - 1] * (1 - alpha) + x_vals[gap_end] * alpha
                        y_interp[j] = y_vals[gap_start - 1] * (1 - alpha) + y_vals[gap_end] * alpha
                        visible_mask[j] = True
        else:
            i += 1
    
    df['x_interp'] = x_interp
    df['y_interp'] = y_interp
    df['valid'] = visible_mask
    
    # Savitzky-Golay smoothing
    df['x_smooth'] = df['x_interp'].copy()
    df['y_smooth'] = df['y_interp'].copy()
    
    valid_indices = np.where(df['valid'])[0]
    if len(valid_indices) > 0:
        segments = np.split(valid_indices, np.where(np.diff(valid_indices) != 1)[0] + 1)
        
        for segment in segments:
            if len(segment) >= window_length: 
                df.loc[segment, 'x_smooth'] = savgol_filter(
                    df.loc[segment, 'x_interp'].values, window_length, polyorder
                )
                df.loc[segment, 'y_smooth'] = savgol_filter(
                    df.loc[segment, 'y_interp'].values, window_length, polyorder
                )
    
    return df


def compute_kinematics(df, fps=30):
    """Compute velocity, acceleration, jerk, and direction features."""
    df = df.copy()
    dt = 1.0 / fps
    
    x = df['x_smooth'].values
    y = df['y_smooth'].values
    
    # Velocity
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    df['vx'] = vx
    df['vy'] = vy
    df['speed'] = np.sqrt(vx**2 + vy**2)
    
    # Acceleration
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    df['ax'] = ax
    df['ay'] = ay
    df['accel_magnitude'] = np.sqrt(ax**2 + ay**2)
    
    # Jerk
    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)
    df['jx'] = jx
    df['jy'] = jy
    df['jerk_magnitude'] = np.sqrt(jx**2 + jy**2)
    
    # Direction and cosine similarity
    df['direction'] = np.arctan2(vy, vx)
    
    v_current = np.stack([vx, vy], axis=1)
    v_prev = np.roll(v_current, 1, axis=0)
    
    dot_product = np.sum(v_current * v_prev, axis=1)
    norm_current = np.linalg.norm(v_current, axis=1) + 1e-8
    norm_prev = np.linalg.norm(v_prev, axis=1) + 1e-8
    
    df['cos_similarity'] = dot_product / (norm_current * norm_prev)
    df['cos_similarity'].iloc[0] = 1.0
    df['angle_change'] = np.arccos(np.clip(df['cos_similarity'], -1, 1))
    
    return df


def full_preprocess(json_input):
    """Complete preprocessing pipeline."""
    df = load_ball_data(json_input)
    df = preprocess_trajectory(df)
    df = compute_kinematics(df)
    return df


# =============================================================================
# Physics-based detector
# =============================================================================

class PhysicsDetector: 
    """Physics-based unsupervised detector for hits and bounces."""
    
    def __init__(self, nms_window=5):
        self.nms_window = nms_window
        self.jerk_threshold = None
        self.accel_threshold = None
    
    def _compute_thresholds(self, df):
        valid = df['valid'].values.astype(bool)
        if valid.sum() > 0:
            self.jerk_threshold = np.percentile(df.loc[valid, 'jerk_magnitude'].dropna(), 90)
            self.accel_threshold = np.percentile(df.loc[valid, 'accel_magnitude'].dropna(), 85)
        else:
            self.jerk_threshold = 10000
            self.accel_threshold = 5000
    
    def detect_bounces(self, df):
        df = df.copy()
        self._compute_thresholds(df)
        
        vy = df['vy'].values.astype(float)
        y_pos = df['y_smooth'].values.astype(float)
        jerk = df['jerk_magnitude'].values.astype(float)
        speed = df['speed'].values.astype(float)
        valid = df['valid'].values.astype(bool)
        
        n = len(df)
        scores = np.zeros(n)
        
        for i in range(2, n-1):
            if not valid[i]: 
                continue
            
            vy_before = max(vy[i-1], vy[i-2])
            vy_after = min(vy[i], vy[i+1] if i+1 < n else vy[i])
            
            vy_reversal = (vy_before > 20) and (vy_after < -5)
            vy_sign_change = (np.sign(vy[i-1]) > 0) and (np.sign(vy[i]) <= 0)
            
            if not (vy_reversal or vy_sign_change):
                continue
            
            window = 9
            start, end = max(0, i - window//2), min(n, i + window//2 + 1)
            local_max = np.max(y_pos[start:end])
            local_min = np.min(y_pos[start:end])
            
            if (local_max - local_min) < 10:
                continue
            
            y_ratio = (y_pos[i] - local_min) / (local_max - local_min + 1e-8)
            
            if y_ratio < 0.80:
                continue
            
            score = 0.5
            score += min(y_ratio - 0.80, 0.20) * 1.5
            score += min(jerk[i] / (self.jerk_threshold + 1e-8), 0.3)
            score += 0.1 if speed[i] > 80 else 0
            
            scores[i] = min(score, 1.0)
        
        candidates = scores > 0.50
        detections = self._apply_nms(candidates, scores)
        df['bounce_detected'] = detections.astype(int)
        return df
    
    def detect_hits(self, df):
        df = df.copy()
        
        cos_sim = df['cos_similarity'].values.astype(float)
        accel = df['accel_magnitude'].values.astype(float)
        jerk = df['jerk_magnitude'].values.astype(float)
        speed = df['speed'].values.astype(float)
        y_pos = df['y_smooth'].values.astype(float)
        vy = df['vy'].values.astype(float)
        valid = df['valid'].values.astype(bool)
        
        n = len(df)
        scores = np.zeros(n)
        bounce_mask = df.get('bounce_detected', pd.Series(np.zeros(n))).values.astype(bool)
        
        for i in range(2, n-1):
            if not valid[i] or bounce_mask[i]: 
                continue
            
            cos_val = cos_sim[i]
            
            if cos_val > 0.80 or speed[i] < 50:
                continue
            
            if cos_val < 0.3:
                score = 0.7
            elif cos_val < 0.5:
                score = 0.55
            elif cos_val < 0.65:
                score = 0.45
            else: 
                score = 0.35
            
            jerk_norm = jerk[i] / (self.jerk_threshold + 1e-8)
            accel_norm = accel[i] / (self.accel_threshold + 1e-8)
            impact = max(jerk_norm, accel_norm)
            
            if impact > 0.8:
                score += 0.20
            elif impact > 0.4:
                score += 0.10
            
            if speed[i] > 200:
                score += 0.10
            elif speed[i] > 120:
                score += 0.05
            
            window = 7
            start, end = max(0, i - window//2), min(n, i + window//2 + 1)
            local_max = np.max(y_pos[start:end])
            if y_pos[i] > local_max * 0.95:
                if np.sign(vy[i-1]) != np.sign(vy[i]):
                    score -= 0.25
            
            scores[i] = max(min(score, 1.0), 0)
        
        candidates = scores > 0.45
        detections = self._apply_nms(candidates, scores)
        df['hit_detected'] = detections.astype(int)
        return df
    
    def _apply_nms(self, candidates, scores):
        result = np.zeros(len(candidates), dtype=bool)
        candidate_indices = np.where(candidates)[0]
        
        if len(candidate_indices) == 0:
            return result
        
        groups = []
        current_group = [candidate_indices[0]]
        
        for idx in candidate_indices[1:]:
            if idx - current_group[-1] <= self.nms_window:
                current_group.append(idx)
            else:
                groups.append(current_group)
                current_group = [idx]
        groups.append(current_group)
        
        for group in groups: 
            best_idx = group[np.argmax(scores[group])]
            result[best_idx] = True
        
        return result
    
    def detect(self, df):
        df = self.detect_bounces(df)
        df = self.detect_hits(df)
        return df


# =============================================================================
# LSTM-based detector
# =============================================================================

class BidirectionalLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super(BidirectionalLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        mid_idx = lstm_out.size(1) // 2
        mid_output = lstm_out[:, mid_idx, :]
        out = self.fc(mid_output)
        return out.squeeze()


class LSTMDetector:
    def __init__(self, model_path=None, scaler_path=None):
        self.sequence_length = 15
        self.hidden_size = 64
        self.num_layers = 2
        self.dropout = 0.3
        self.nms_window = 5
        self.feature_cols = [
            'vx', 'vy', 'speed',
            'ax', 'ay', 'accel_magnitude',
            'jx', 'jy', 'jerk_magnitude',
            'cos_similarity', 'angle_change',
            'x_smooth', 'y_smooth'
        ]
        
        self.hit_model = None
        self.bounce_model = None
        self.scaler = None
        
        if model_path and scaler_path: 
            self.load_model(model_path, scaler_path)
    
    def load_model(self, model_path, scaler_path):
        if not Path(scaler_path).exists():
            print(f"Error: Scaler not found at {scaler_path}")
            return
        if not Path(model_path).exists():
            print(f"Error: Model not found at {model_path}")
            return

        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        
        config = checkpoint['config']
        self.sequence_length = config['sequence_length']
        self.hidden_size = config['hidden_size']
        self.num_layers = config['num_layers']
        self.dropout = config.get('dropout', 0.3)
        self.nms_window = config.get('nms_window', 5)
        self.feature_cols = config['feature_cols']
        
        input_size = len(self.feature_cols)
        
        self.hit_model = BidirectionalLSTM(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(DEVICE)
        self.hit_model.load_state_dict(checkpoint['hit_model'])
        self.hit_model.eval()
        
        self.bounce_model = BidirectionalLSTM(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(DEVICE)
        self.bounce_model.load_state_dict(checkpoint['bounce_model'])
        self.bounce_model.eval()
    
    def _get_features(self, df):
        features = df[self.feature_cols].copy()
        features = features.fillna(0).replace([np.inf, -np.inf], 0)
        return features.values
    
    def predict(self, df):
        df = df.copy()
        valid_mask = df['valid'].values.astype(bool)
        
        df['hit_detected'] = 0
        df['bounce_detected'] = 0
        
        df_valid = df[valid_mask].reset_index(drop=True)
        
        if len(df_valid) < self.sequence_length:
            return df
        
        X = self._get_features(df_valid)
        
        # Check if scaler is loaded
        if self.scaler is None:
            print("Warning: Scaler not loaded. Skipping prediction.")
            return df
            
        X_scaled = self.scaler.transform(X)
        
        half_seq = self.sequence_length // 2
        
        sequences = []
        indices = []
        
        for i in range(half_seq, len(X_scaled) - half_seq):
            seq = X_scaled[i - half_seq:i + half_seq + 1]
            if len(seq) == self.sequence_length:
                sequences.append(seq)
                indices.append(i)
        
        if len(sequences) == 0:
            return df
        
        sequences = torch.FloatTensor(np.array(sequences)).to(DEVICE)
        
        hit_probs = np.zeros(len(df_valid))
        bounce_probs = np.zeros(len(df_valid))
        
        with torch.no_grad():
            if self.hit_model:
                hit_preds = self.hit_model(sequences).cpu().numpy()
                for idx, prob in zip(indices, hit_preds):
                    hit_probs[idx] = prob
            
            if self.bounce_model:
                bounce_preds = self.bounce_model(sequences).cpu().numpy()
                for idx, prob in zip(indices, bounce_preds):
                    bounce_probs[idx] = prob
        
        valid_indices = df.index[valid_mask].tolist()
        
        hit_detected = self._apply_nms(hit_probs, 0.5)
        bounce_detected = self._apply_nms(bounce_probs, 0.5)
        
        for i, orig_idx in enumerate(valid_indices):
            if i < len(hit_detected):
                df.loc[orig_idx, 'hit_detected'] = hit_detected[i]
                df.loc[orig_idx, 'bounce_detected'] = bounce_detected[i]
        
        return df
    
    def _apply_nms(self, probs, threshold):
        candidates = probs > threshold
        result = np.zeros(len(candidates), dtype=int)
        
        candidate_indices = np.where(candidates)[0]
        if len(candidate_indices) == 0:
            return result
        
        groups = []
        current_group = [candidate_indices[0]]
        
        for idx in candidate_indices[1:]:
            if idx - current_group[-1] <= self.nms_window:
                current_group.append(idx)
            else:
                groups.append(current_group)
                current_group = [idx]
        groups.append(current_group)
        
        for group in groups: 
            best_idx = group[np.argmax(probs[group])]
            result[best_idx] = 1
        
        return result


# =============================================================================
# Main detection functions
# =============================================================================

def unsupervised_hit_bounce_detection(json_input):
    """
    Unsupervised physics-based hit and bounce detection.
    
    Args: 
        json_input:  Path to JSON file or dictionary with ball tracking data
        
    Returns: 
        dict: Input data enriched with 'pred_action' field
    """
    if isinstance(json_input, (str, Path)):
        with open(json_input, 'r') as f:
            original_data = json.load(f)
    else:
        original_data = json_input
    
    df = full_preprocess(json_input)
    
    detector = PhysicsDetector(nms_window=5)
    df = detector.detect(df)
    
    output_data = {}
    for frame_str, values in original_data.items():
        frame = int(frame_str)
        frame_df = df[df['frame'] == frame]
        
        if len(frame_df) > 0:
            row = frame_df.iloc[0]
            if row.get('hit_detected', 0) == 1:
                pred_action = 'hit'
            elif row.get('bounce_detected', 0) == 1:
                pred_action = 'bounce'
            else: 
                pred_action = 'air'
        else:
            pred_action = 'air'
        
        output_data[frame_str] = {
            'x': values['x'],
            'y': values['y'],
            'visible': values['visible'],
            'action': values.get('action', 'air'),
            'pred_action': pred_action
        }
    
    return output_data


def supervised_hit_bounce_detection(json_input):
    """
    Supervised LSTM-based hit and bounce detection.
    
    Args: 
        json_input:  Path to JSON file or dictionary with ball tracking data
        
    Returns:
        dict:  Input data enriched with 'pred_action' field
    """
    if isinstance(json_input, (str, Path)):
        with open(json_input, 'r') as f:
            original_data = json.load(f)
    else:
        original_data = json_input
    
    df = full_preprocess(json_input)
    
    detector = LSTMDetector(model_path=MODEL_PATH, scaler_path=SCALER_PATH)
    df = detector.predict(df)
    
    output_data = {}
    for frame_str, values in original_data.items():
        frame = int(frame_str)
        frame_df = df[df['frame'] == frame]
        
        if len(frame_df) > 0:
            row = frame_df.iloc[0]
            if row.get('hit_detected', 0) == 1:
                pred_action = 'hit'
            elif row.get('bounce_detected', 0) == 1:
                pred_action = 'bounce'
            else: 
                pred_action = 'air'
        else: 
            pred_action = 'air'
        
        output_data[frame_str] = {
            'x': values['x'],
            'y': values['y'],
            'visible': values['visible'],
            'action': values.get('action', 'air'),
            'pred_action': pred_action
        }
    
    return output_data


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_json> [method]")
        print("  method: 'unsupervised' or 'supervised' (default: supervised)")
        sys.exit(1)
    
    json_path = sys.argv[1]
    method = sys.argv[2] if len(sys.argv) > 2 else 'supervised'
    
    if method == 'unsupervised': 
        result = unsupervised_hit_bounce_detection(json_path)
    else:
        result = supervised_hit_bounce_detection(json_path)
    
    pred_counts = {'hit': 0, 'bounce': 0, 'air': 0}
    for values in result.values():
        pred_counts[values['pred_action']] += 1
    
    print(f"Total frames: {len(result)}")
    print(f"Hits: {pred_counts['hit']}, Bounces: {pred_counts['bounce']}, Air: {pred_counts['air']}")
    
    output_path = json_path.replace('.json', '_predictions.json')
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Output saved to: {output_path}")