import numpy as np

class KalmanFilter:
    def __init__(self, initial_state):
        """
        Initialize the Kalman Filter for a 4-state vector.
        Args:
        - initial_state: List containing initial [x, y, x', y']
        """
        # State transition matrix (F)
        # Models constant velocity.
        F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        # Observation matrix (H)
        # Only position is observable directly.
        H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        # Process noise covariance (Q)
        Q = np.diag([0.1,0.1,0.1,0.1])

        # Measurement noise covariance (R)
        R = np.diag([1, 1])

        # Initial estimate error covariance (P)
        P = np.eye(4)

        # Initial state estimate
        self.F = F
        self.H = H
        self.Q = Q
        self.R = R
        self.P = P
        self.height = initial_state[3]
        self.width = initial_state[2]
        print(initial_state[:2]+[-1,1])
        self.x = np.array(np.concatenate((initial_state[:2],[-1,1]))).reshape(4, 1)

    def predict(self):
        """Prediction step of the Kalman filter."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        # Return the predicted state (position only)
        return (np.concatenate((self.x[:2].flatten(), np.array([self.width, self.height]))))


    def update(self, z):
        """
        Update step of the Kalman filter.
        Args:
        - z: Observation (measurement) vector [x, y]
        """
        self.width = z[2]
        self.height = z[3]
        z = np.array(z[:2]).reshape(2, 1)
        y = z - self.H @ self.x  # Measurement residual
        S = self.H @ self.P @ self.H.T + self.R  # Residual covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + K @ y  # Update state estimate
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P  # Update error covariance

    def status(self):
        """Print the current state and covariance."""
        print("State estimate (x):\n", self.x)
        print("Estimate error covariance (P):\n", self.P)

# # Example usage
# if __name__ == "__main__":
#     # Initialize the Kalman Filter with an initial state [x, y, x', y']
#     kf = KalmanFilter([100, 50, 5, 3])

#     # Simulate a series of measurements
#     measurements = [
#         [102, 52],
#         [105, 55],
#         [110, 60]
#     ]

#     for i, z in enumerate(measurements):
#         print(f"\nIteration {i+1}:")
#         predicted_state = kf.predict()
#         print("Predicted state:", predicted_state)
#         kf.update(z)  # Update with the measurement
#         kf.status()
