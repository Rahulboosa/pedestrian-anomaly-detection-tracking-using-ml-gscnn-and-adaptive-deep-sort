"""
Kalman Filter with Glowworm Swarm Optimization (GSO)
Part of MLGSCNN (Multi-Level Glowworm Swarm CNN)

This replaces the WPO (Waterwheel Parameter Optimization) with GSO
for optimizing Kalman Filter parameters (Q matrix).
"""

import numpy as np
from glowworm_swarm_optimization import GlowwormSwarmOptimization


class KalmanFilterGSO:
    """
    Kalman Filter with GSO-based parameter optimization
    
    This is used in the MLGSCNN framework at Level 2:
    - Level 1: CNN feature extraction (YOLOv5)
    - Level 2: Kalman filter Q matrix optimization using GSO (THIS CLASS)
    - Level 3: Hungarian algorithm for tracking association
    """
    
    def __init__(self, initial):
        """
        Initialize the Kalman Filter for a 4-state vector.
        Args:
        - initial: List containing initial [x, y, width, height]
        """
        # State transition matrix (F)
        # Models constant velocity motion
        self.F = np.array([
            [1, 0, 1, 0],  # x = x + vx
            [0, 1, 0, 1],  # y = y + vy
            [0, 0, 1, 0],  # vx = vx
            [0, 0, 0, 1]   # vy = vy
        ])

        # Observation matrix (H)
        # Only position is observable directly
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        # Process noise covariance (Q) - will be optimized by GSO
        self.Q = np.diag([0.1, 0.1, 0.1, 0.1])

        # Measurement noise covariance (R)
        self.R = np.diag([1, 1])

        # Initial estimate error covariance (P)
        self.P = np.eye(4)

        # Initial state estimate [x, y, vx, vy]
        self.x = np.zeros(4).reshape(4, 1)
        self.width = initial[2]
        self.height = initial[3]
        self.x[0][0] = initial[0]  # x position
        self.x[1][0] = initial[1]  # y position
        self.x[2][0] = -1  # vx velocity (will be estimated)
        self.x[3][0] = 1   # vy velocity (will be estimated)

    def predict(self):
        """Prediction step of the Kalman filter."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        """
        Update step of the Kalman filter.
        Args:
        - z: Observation (measurement) vector [x, y, width, height] or [-1, -1, -1, -1] for missed detection
        """
        # Handle missing detection
        if z[0] != -1 or self.x[0] == 0:
            self.width = z[2]
            self.height = z[3]
        else:
            # Use predicted state for missing detection
            z = ((self.x).reshape(1, 4))[0]
        
        z = np.array(z[:2]).reshape(2, 1)
        
        # Innovation (measurement residual)
        y = z - self.H @ self.x
        
        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R
        
        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # Update state estimate
        self.x = self.x + K @ y
        
        # Update error covariance
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P

    def optimize_Q_with_gso(self, measurements, n_glowworms=15, max_iterations=50, verbose=False):
        """
        Optimize Q matrix using Glowworm Swarm Optimization (GSO)
        
        This is the key improvement over WPO (Waterwheel Parameter Optimization).
        GSO is more effective at finding global optima in multimodal landscapes.
        
        Args:
        - measurements: List of measurements [x, y, width, height]
        - n_glowworms: Number of glowworms in swarm
        - max_iterations: Maximum GSO iterations
        - verbose: Print optimization progress
        
        Returns:
        - Optimized Q matrix (4x4 numpy array)
        """
        # Define bounds for Q matrix diagonal elements
        bounds = [(1e-5, 1.0)] * 4
        
        # Define fitness function for GSO
        def fitness_function(Q_diag):
            return self.cost_function_gso(Q_diag, measurements)
        
        # Create GSO optimizer
        gso = GlowwormSwarmOptimization(
            fitness_function=fitness_function,
            bounds=bounds,
            n_glowworms=n_glowworms,
            max_iterations=max_iterations,
            luciferin_decay=0.4,
            luciferin_enhancement=0.6,
            step_size=0.03,
            minimize=True
        )
        
        # Run optimization
        best_Q_diag, best_error = gso.optimize(verbose=verbose)
        
        if verbose:
            print(f"\nGSO Optimization Complete:")
            print(f"  Best Q diagonal: {best_Q_diag}")
            print(f"  Best tracking error: {best_error:.6f}")
        
        return np.diag(best_Q_diag)

    def cost_function_gso(self, Q_diag, measurements):
        """
        Cost function for GSO optimization.
        Measures tracking error with given Q matrix.
        
        Args:
        - Q_diag: Diagonal elements of Q matrix
        - measurements: List of measurements
        
        Returns:
        - Total tracking error (lower is better)
        """
        # Temporarily set Q matrix
        temp_Q = np.diag(Q_diag)
        
        # Initialize temporary Kalman filter
        temp_x = np.zeros(4).reshape(4, 1)
        temp_P = np.eye(4)
        temp_x[0][0] = measurements[0][0]
        temp_x[1][0] = measurements[0][1]
        temp_x[2][0] = -1
        temp_x[3][0] = 1
        
        error = 0
        
        for measurement in measurements[1:]:
            # Predict
            temp_x = self.F @ temp_x
            temp_P = self.F @ temp_P @ self.F.T + temp_Q
            
            # Calculate error for valid detections
            if measurement[0] != -1:
                predicted_pos = temp_x[:2].reshape(1, 2)[0]
                actual_pos = measurement[:2]
                error += np.sum((predicted_pos - actual_pos) ** 2)
                
                # Update
                z = np.array(measurement[:2]).reshape(2, 1)
                y = z - self.H @ temp_x
                S = self.H @ temp_P @ self.H.T + self.R
                K = temp_P @ self.H.T @ np.linalg.inv(S)
                temp_x = temp_x + K @ y
                I = np.eye(4)
                temp_P = (I - K @ self.H) @ temp_P
            else:
                # For missing detection, update with predicted state
                z = temp_x[:2].reshape(2, 1)
                y = z - self.H @ temp_x
                S = self.H @ temp_P @ self.H.T + self.R
                K = temp_P @ self.H.T @ np.linalg.inv(S)
                temp_x = temp_x + K @ y
                I = np.eye(4)
                temp_P = (I - K @ self.H) @ temp_P
        
        return error


def compute(measurements, use_gso=True, verbose=False):
    """
    Main function to compute optimized tracking using MLGSCNN approach.
    
    This implements Level 2 of MLGSCNN:
    - Uses GSO to optimize Kalman Filter parameters
    - Provides better tracking than traditional WPO
    
    Args:
    - measurements: List of measurements [x, y, width, height]
    - use_gso: If True, use GSO optimization; if False, use default Q
    - verbose: Print optimization details
    
    Returns:
    - pred: List of predicted/tracked positions
    """
    if len(measurements) == 0:
        return []
    
    # Initialize Kalman Filter
    kf = KalmanFilterGSO(measurements[0])
    
    # Optimize Q matrix using GSO
    if use_gso and len(measurements) > 5:
        if verbose:
            print(f"Optimizing Q matrix using GSO for {len(measurements)} measurements...")
        
        optimized_Q = kf.optimize_Q_with_gso(
            measurements,
            n_glowworms=15,
            max_iterations=30,
            verbose=verbose
        )
        kf.Q = optimized_Q
        
        if verbose:
            print(f"Optimized Q matrix:\n{optimized_Q}")
    
    # Run tracking with optimized parameters
    kf2 = KalmanFilterGSO(measurements[0])
    kf2.Q = kf.Q
    
    pred = [measurements[0]]
    
    for measurement in measurements[1:]:
        kf2.predict()
        
        if measurement[0] != -1:
            # Valid detection
            pred.append(measurement)
            kf2.update(measurement)
        else:
            # Missing detection - use predicted state
            predicted_state = np.concatenate((
                (np.array(kf2.x[:2]).reshape(1, 2))[0],
                np.array([kf2.width, kf2.height])
            ))
            pred.append(predicted_state)
            kf2.update([-1, -1, kf2.width, kf2.height])
    
    return pred


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("MLGSCNN - Kalman Filter with GSO Optimization")
    print("=" * 60)
    
    # Simulate some measurements with noise and missing detections
    np.random.seed(42)
    true_trajectory = [[100 + i*2, 50 + i*1.5, 30, 40] for i in range(20)]
    
    # Add noise and simulate some missing detections
    measurements = []
    for i, pos in enumerate(true_trajectory):
        if i % 5 == 4:  # Simulate missing detection every 5th frame
            measurements.append([-1, -1, -1, -1])
        else:
            noisy_pos = [
                pos[0] + np.random.normal(0, 2),
                pos[1] + np.random.normal(0, 2),
                pos[2],
                pos[3]
            ]
            measurements.append(noisy_pos)
    
    print(f"\nTesting with {len(measurements)} measurements")
    print("(Including missing detections marked as [-1, -1, -1, -1])")
    
    # Run tracking with GSO optimization
    predictions = compute(measurements, use_gso=True, verbose=True)
    
    print(f"\n✓ Tracking complete! Generated {len(predictions)} predictions")
    
    # Calculate tracking accuracy
    valid_count = 0
    total_error = 0
    for i, (true_pos, pred_pos) in enumerate(zip(true_trajectory, predictions)):
        if measurements[i][0] != -1:
            error = np.sqrt((true_pos[0] - pred_pos[0])**2 + (true_pos[1] - pred_pos[1])**2)
            total_error += error
            valid_count += 1
    
    avg_error = total_error / valid_count if valid_count > 0 else 0
    print(f"\nAverage tracking error: {avg_error:.2f} pixels")
