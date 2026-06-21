"""
Glowworm Swarm Optimization (GSO) Algorithm
Bio-inspired optimization based on firefly behavior

Used in MLGSCNN (Multi-Level Glowworm Swarm CNN) for:
- Level 1: CNN feature optimization
- Level 2: Kalman filter parameter optimization
- Level 3: Tracking association optimization
"""

import numpy as np
from typing import Callable, Tuple, List


class GlowwormSwarmOptimization:
    """
    Glowworm Swarm Optimization Algorithm
    
    Parameters:
    -----------
    fitness_function : Callable
        Objective function to minimize/maximize
    bounds : List[Tuple[float, float]]
        Parameter bounds [(min1, max1), (min2, max2), ...]
    n_glowworms : int
        Number of glowworms in the swarm
    max_iterations : int
        Maximum number of iterations
    luciferin_decay : float
        Luciferin decay constant (ρ), default 0.4
    luciferin_enhancement : float
        Luciferin enhancement constant (γ), default 0.6
    step_size : float
        Movement step size (s), default 0.03
    initial_range : float
        Initial decision range (r_d), default 0.3
    sensor_range : float
        Maximum sensor range (r_s), default 1.0
    beta : float
        Neighborhood range update constant (β), default 0.08
    nt : int
        Desired number of neighbors (n_t), default 5
    minimize : bool
        True to minimize, False to maximize fitness
    """
    
    def __init__(
        self,
        fitness_function: Callable,
        bounds: List[Tuple[float, float]],
        n_glowworms: int = 20,
        max_iterations: int = 100,
        luciferin_decay: float = 0.4,
        luciferin_enhancement: float = 0.6,
        step_size: float = 0.03,
        initial_range: float = 0.3,
        sensor_range: float = 1.0,
        beta: float = 0.08,
        nt: int = 5,
        minimize: bool = True
    ):
        self.fitness_function = fitness_function
        self.bounds = np.array(bounds)
        self.n_glowworms = n_glowworms
        self.max_iterations = max_iterations
        self.rho = luciferin_decay  # ρ
        self.gamma = luciferin_enhancement  # γ
        self.step_size = step_size  # s
        self.r_d = initial_range  # Initial decision range
        self.r_s = sensor_range  # Sensor range
        self.beta = beta  # β
        self.nt = nt  # Desired number of neighbors
        self.minimize = minimize
        self.dimension = len(bounds)
        
        # Initialize glowworm positions randomly within bounds
        self.positions = np.random.uniform(
            low=self.bounds[:, 0],
            high=self.bounds[:, 1],
            size=(self.n_glowworms, self.dimension)
        )
        
        # Initialize luciferin levels
        self.luciferin = np.ones(self.n_glowworms) * 5.0
        
        # Initialize decision ranges
        self.ranges = np.ones(self.n_glowworms) * self.r_d
        
        # Best solution tracking
        self.best_position = None
        self.best_fitness = float('inf') if minimize else float('-inf')
        self.fitness_history = []
        
    def evaluate_fitness(self, position: np.ndarray) -> float:
        """Evaluate fitness at given position"""
        # Ensure position is within bounds
        position = np.clip(position, self.bounds[:, 0], self.bounds[:, 1])
        fitness = self.fitness_function(position)
        return fitness
    
    def update_luciferin(self):
        """Update luciferin levels for all glowworms"""
        for i in range(self.n_glowworms):
            fitness = self.evaluate_fitness(self.positions[i])
            
            # For minimization, we want lower fitness to have higher luciferin
            if self.minimize:
                fitness_value = -fitness
            else:
                fitness_value = fitness
            
            # Luciferin update: l_i(t+1) = (1-ρ) × l_i(t) + γ × J(x_i(t+1))
            self.luciferin[i] = (1 - self.rho) * self.luciferin[i] + self.gamma * fitness_value
            
            # Track best solution
            if self.minimize:
                if fitness < self.best_fitness:
                    self.best_fitness = fitness
                    self.best_position = self.positions[i].copy()
            else:
                if fitness > self.best_fitness:
                    self.best_fitness = fitness
                    self.best_position = self.positions[i].copy()
    
    def find_neighbors(self, i: int) -> List[int]:
        """
        Find neighbors of glowworm i within its decision range
        that have higher luciferin
        """
        neighbors = []
        for j in range(self.n_glowworms):
            if i != j:
                # Calculate Euclidean distance
                distance = np.linalg.norm(self.positions[i] - self.positions[j])
                
                # Check if j is within decision range and has higher luciferin
                if distance < self.ranges[i] and self.luciferin[j] > self.luciferin[i]:
                    neighbors.append(j)
        
        return neighbors
    
    def select_neighbor(self, i: int, neighbors: List[int]) -> int:
        """
        Probabilistically select a neighbor based on luciferin levels
        """
        if not neighbors:
            return None
        
        # Calculate probabilities based on luciferin differences
        luciferin_diffs = np.array([self.luciferin[j] - self.luciferin[i] for j in neighbors])
        probabilities = luciferin_diffs / np.sum(luciferin_diffs)
        
        # Select neighbor based on probabilities
        selected = np.random.choice(neighbors, p=probabilities)
        return selected
    
    def move_glowworm(self, i: int):
        """Move glowworm i toward a brighter neighbor"""
        neighbors = self.find_neighbors(i)
        
        if neighbors:
            # Select a neighbor probabilistically
            j = self.select_neighbor(i, neighbors)
            
            if j is not None:
                # Move toward selected neighbor
                direction = self.positions[j] - self.positions[i]
                distance = np.linalg.norm(direction)
                
                if distance > 0:
                    # Movement: x_i(t+1) = x_i(t) + s × (x_j(t) - x_i(t)) / ||x_j(t) - x_i(t)||
                    self.positions[i] = self.positions[i] + self.step_size * (direction / distance)
                    
                    # Ensure position stays within bounds
                    self.positions[i] = np.clip(self.positions[i], self.bounds[:, 0], self.bounds[:, 1])
    
    def update_decision_range(self, i: int, n_neighbors: int):
        """
        Update decision range for glowworm i based on number of neighbors
        """
        # Range update: r_i(t+1) = min{r_s, max{0, r_i(t) + β(n_t - |N_i(t)|)}}
        self.ranges[i] = min(
            self.r_s,
            max(0, self.ranges[i] + self.beta * (self.nt - n_neighbors))
        )
    
    def optimize(self, verbose: bool = False) -> Tuple[np.ndarray, float]:
        """
        Run the GSO optimization algorithm
        
        Returns:
        --------
        best_position : np.ndarray
            Best parameter values found
        best_fitness : float
            Best fitness value
        """
        for iteration in range(self.max_iterations):
            # Phase 1: Update luciferin levels
            self.update_luciferin()
            
            # Phase 2: Movement phase
            for i in range(self.n_glowworms):
                neighbors = self.find_neighbors(i)
                n_neighbors = len(neighbors)
                
                # Move toward brighter neighbors
                self.move_glowworm(i)
                
                # Update decision range
                self.update_decision_range(i, n_neighbors)
            
            # Track fitness history
            self.fitness_history.append(self.best_fitness)
            
            if verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}/{self.max_iterations}: Best Fitness = {self.best_fitness:.6f}")
        
        return self.best_position, self.best_fitness


def optimize_parameters_with_gso(
    fitness_function: Callable,
    bounds: List[Tuple[float, float]],
    n_glowworms: int = 20,
    max_iterations: int = 100,
    verbose: bool = False
) -> Tuple[np.ndarray, float]:
    """
    Convenience function to optimize parameters using GSO
    
    Parameters:
    -----------
    fitness_function : Callable
        Function to minimize (takes numpy array, returns scalar)
    bounds : List[Tuple[float, float]]
        Parameter bounds
    n_glowworms : int
        Number of glowworms
    max_iterations : int
        Maximum iterations
    verbose : bool
        Print progress
    
    Returns:
    --------
    best_params : np.ndarray
        Optimized parameters
    best_fitness : float
        Best fitness value
    """
    gso = GlowwormSwarmOptimization(
        fitness_function=fitness_function,
        bounds=bounds,
        n_glowworms=n_glowworms,
        max_iterations=max_iterations,
        minimize=True
    )
    
    return gso.optimize(verbose=verbose)


# Example usage and testing
if __name__ == "__main__":
    # Test with Rastrigin function (multimodal optimization problem)
    def rastrigin(x):
        """Rastrigin function - a common test function for optimization"""
        A = 10
        n = len(x)
        return A * n + np.sum(x**2 - A * np.cos(2 * np.pi * x))
    
    # Define bounds for 2D optimization
    bounds = [(-5.12, 5.12), (-5.12, 5.12)]
    
    print("Testing GSO on Rastrigin function (2D)")
    print("Global minimum is at (0, 0) with f(x) = 0")
    print("-" * 50)
    
    best_pos, best_fit = optimize_parameters_with_gso(
        fitness_function=rastrigin,
        bounds=bounds,
        n_glowworms=30,
        max_iterations=100,
        verbose=True
    )
    
    print("\n" + "=" * 50)
    print("Optimization Results:")
    print(f"Best position: {best_pos}")
    print(f"Best fitness: {best_fit:.6f}")
    print(f"Error from true minimum: {np.linalg.norm(best_pos):.6f}")
