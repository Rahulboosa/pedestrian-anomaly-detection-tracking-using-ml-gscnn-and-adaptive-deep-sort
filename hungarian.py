import numpy as np
from scipy.optimize import linear_sum_assignment

def compute_cost_matrix(detected_positions, tracked_positions):
    """
    Computes the cost matrix based on the Euclidean distance between 
    detected and tracked positions.
    Each position is represented by 4 points: [x, y, width, height].
    """
    n, m = len(detected_positions), len(tracked_positions)
    cost_matrix = np.zeros((n, m))

    for i in range(n):
        for j in range(m):
            # Compute Euclidean distance between the centers of the bounding boxes
            detected = detected_positions[i]
            tracked = tracked_positions[j]
            
            detected_center = np.array([detected[0], detected[1],detected[2],detected[3]])
            tracked_center = np.array([tracked[0], tracked[1],tracked[2],tracked[3]])
            
            cost_matrix[i][j] = np.linalg.norm(detected_center - tracked_center)
    
    return cost_matrix

def hungarian_algorithm_mahalanobis(detected_positions, tracked_positions):
    """
    Assigns detected positions to tracked positions using the Hungarian algorithm.
    
    Parameters:
        detected_positions (list of list): List of detected positions, each [x, y, width, height].
        tracked_positions (list of list): List of tracked positions, each [x, y, width, height].
    
    Returns:
        list of tuples: Assignment pairs as (detected_index, tracked_index).
    """
    n, m = len(detected_positions), len(tracked_positions)

    # Compute the cost matrix
    cost_matrix = compute_cost_matrix(detected_positions, tracked_positions)
    print(cost_matrix)
    # Pad the cost matrix if necessary to handle unequal numbers of detections and tracks
    if n != m:
        size = max(n, m)
        padded_matrix = np.full((size, size), np.max(cost_matrix) + 1)
        padded_matrix[:n, :m] = cost_matrix
        cost_matrix = padded_matrix

    # Apply the Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Extract valid assignments
    assignments = [(i, j) for i, j in zip(row_ind, col_ind) if i < n and j < m]
    return assignments

# Example usage
# detected_positions = [[147.5, 117.5, 19.0, 35.0], [16.0, 154.0, 28.0, 8.0]] 
# tracked_positions = [[41.410885503554944, 152.26018136491433, 31.450044584190422, 10.353517661637104], [192.5001525917011, 78.49996185207472, 18.50000953698132, 34.499961852074726]]

# assignments = hungarian_algorithm_mahalanobis(detected_positions, tracked_positions)
# print("Assignments:", assignments)

