import numpy as np
import random
import math
from typing import Tuple, List, Callable, Optional

class QHIPFA:
    def __init__(self, 
                 population_size: int = 30,
                 max_iterations: int = 3000,
                 dimensions: int = 10,
                 lower_bound: float = -100,
                 upper_bound: float = 100,
                 random_seed: int = None):
        """
        Initialize QHIPFA optimizer with optional random seed for reproducibility
        
        Args:
            population_size: Number of agents in population
            max_iterations: Maximum number of iterations
            dimensions: Problem dimensions
            lower_bound: Lower bound of search space
            upper_bound: Upper bound of search space
            random_seed: Optional seed for reproducibility
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)
            
        self.N = population_size
        self.max_iter = max_iterations
        self.dim = dimensions
        self.lb = lower_bound
        self.ub = upper_bound
        self.population = None
        self.fitness = None
        self.pathfinder_idx = 0  # Always keep pathfinder at index 0
        self.pathfinder_fitness = float('inf')
        self.best_fitness_history = []
        self.function_evaluations = 0  # Track total evaluations
        
    def initialize_population(self):
        """Initialize random population within bounds"""
        self.population = np.random.uniform(
            self.lb, self.ub, (self.N, self.dim)
        )
        self.fitness = np.full(self.N, float('inf'))
        
    def evaluate_population(self, objective_function: Callable, 
                          evaluate_all: bool = True, indices: list = None):
        """
        Efficient fitness evaluation - only evaluate when necessary
        
        Args:
            objective_function: Function to optimize
            evaluate_all: Whether to evaluate all individuals
            indices: Specific indices to evaluate if not all
        """
        if evaluate_all:
            for i in range(self.N):
                self.fitness[i] = objective_function(self.population[i])
            self.function_evaluations += self.N
            indices_to_check = range(self.N)
        else:
            # Only evaluate specific indices
            if indices is None:
                return
            for idx in indices:
                self.fitness[idx] = objective_function(self.population[idx])
                self.function_evaluations += 1
            indices_to_check = indices
            
        # Update pathfinder if better solution found
        for idx in indices_to_check:
            if self.fitness[idx] < self.pathfinder_fitness:
                # Swap with pathfinder position (index 0)
                if idx != 0:
                    # Swap population
                    self.population[[0, idx]] = self.population[[idx, 0]]
                    # Swap fitness
                    self.fitness[0], self.fitness[idx] = self.fitness[idx], self.fitness[0]
                
                self.pathfinder_fitness = self.fitness[0]
        
    def check_bounds(self, position: np.ndarray) -> np.ndarray:
        """Ensure position is within bounds"""
        return np.clip(position, self.lb, self.ub)
        
    def update_pathfinder(self, iteration: int, prev_pathfinder: np.ndarray):
        """Update pathfinder position using Equation 4"""
        new_pathfinder = np.zeros(self.dim)
        
        for d in range(self.dim):
            r3 = np.random.random()
            # Fluctuation vector A (Equation 6)
            u2 = np.random.uniform(-1, 1)
            A = u2 * np.exp(-2 * iteration / self.max_iter)
            
            new_pathfinder[d] = (self.population[0][d] + 
                                2 * r3 * (self.population[0][d] - prev_pathfinder[d]) + A)
                                
        return self.check_bounds(new_pathfinder)
        
    def update_agents_pfa(self, iteration: int):
        """
        Update agents using standard PFA - fixed to avoid repeated evaluations
        """
        changed_indices = []
        
        for i in range(1, self.N):  # Skip pathfinder at index 0
            # Generate random coefficients
            a = np.random.uniform(1, 2)
            b = np.random.uniform(1, 2)
            
            # Select random neighbor j (can include pathfinder)
            j = np.random.randint(0, self.N)
            while j == i:
                j = np.random.randint(0, self.N)
                
            # Calculate vibration vector e
            u1 = np.random.uniform(-1, 1, self.dim)
            D_ij = np.linalg.norm(self.population[i] - self.population[j])
            e = (1 - iteration / self.max_iter) * u1 * D_ij
            
            # Random vectors R1, R2
            r1 = np.random.random(self.dim)
            r2 = np.random.random(self.dim)
            R1 = a * r1
            R2 = b * r2
            
            # Update position using Equation 3
            new_position = (self.population[i] + 
                           R1 * (self.population[j] - self.population[i]) +
                           R2 * (self.population[0] - self.population[i]) + e)  # Use index 0 as pathfinder
                           
            new_position = self.check_bounds(new_position)
            
            if not np.array_equal(new_position, self.population[i]):
                self.population[i] = new_position
                changed_indices.append(i)
                
        return changed_indices
        
    def quadratic_interpolation(self, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray,
                              f1: float, f2: float, f3: float) -> np.ndarray:
        """
        Apply Quadratic Interpolation using correct parabola extremum formula
        For each dimension d, finds extremum of parabola through 3 points
        """
        x_qi = np.zeros(self.dim)
        
        for d in range(self.dim):
            # Standard closed form for parabola extremum
            numerator = (f1 * (x2[d]**2 - x3[d]**2) + 
                        f2 * (x3[d]**2 - x1[d]**2) + 
                        f3 * (x1[d]**2 - x2[d]**2))
            
            denominator = 2 * (f1 * (x2[d] - x3[d]) + 
                               f2 * (x3[d] - x1[d]) + 
                               f3 * (x1[d] - x2[d]))
            
            if abs(denominator) > 1e-12:  # Numerical stability check
                x_qi[d] = numerator / denominator
            else:
                # Fallback: choose best of the three points for this dimension
                best_idx = np.argmin([f1, f2, f3])
                if best_idx == 0:
                    x_qi[d] = x1[d]
                elif best_idx == 1:
                    x_qi[d] = x2[d]
                else:
                    x_qi[d] = x3[d]
                    
            # Additional fallback: if result is outside reasonable bounds
            if not (self.lb <= x_qi[d] <= self.ub):
                # Use best point with small perturbation
                best_vals = [x1[d], x2[d], x3[d]]
                best_idx = np.argmin([f1, f2, f3])
                perturbation = np.random.uniform(-0.01, 0.01) * (self.ub - self.lb)
                x_qi[d] = best_vals[best_idx] + perturbation
                
        return self.check_bounds(x_qi)
        
    def salp_swarm_update(self, agent_idx: int, iteration: int, 
                         food_position: np.ndarray) -> np.ndarray:
        """
        Apply Salp Swarm Algorithm update with correct per-dimension bounds
        """
        new_position = np.zeros(self.dim)
        
        # Calculate c1 parameter (correct as per paper)
        c1 = 2 * np.exp(-4 * (iteration / self.max_iter) ** 2)
        
        for d in range(self.dim):
            c2 = np.random.random()
            c3 = np.random.random()
            
            # Per-dimension bounds (assuming symmetric bounds for simplicity)
            # For non-symmetric bounds, you'd have separate lb_d, ub_d arrays
            lb_d = self.lb if np.isscalar(self.lb) else self.lb[d]
            ub_d = self.ub if np.isscalar(self.ub) else self.ub[d]
            
            # Canonical SSA leader update formula
            rand_in_bound = lb_d + c2 * (ub_d - lb_d)
            
            if c3 >= 0.5:
                new_position[d] = food_position[d] + c1 * rand_in_bound
            else:
                new_position[d] = food_position[d] - c1 * rand_in_bound
                                 
        return self.check_bounds(new_position)
        
    def hybrid_enhancement(self, iteration: int, objective_function: Callable):
        """
        Apply hybrid QI and SSA enhancement with proper selection logic
        """
        changed_indices = []
        
        for i in range(self.N):
            new_position = None
            
            if i < self.N // 2:
                # First half: Apply SSA
                new_position = self.salp_swarm_update(i, iteration, self.population[0])
                
            else:
                # Second half: Apply QI
                # Select three individuals: best (index 0) + two random
                indices = [0]  # Best individual (pathfinder)
                remaining = list(range(1, self.N))  # Exclude pathfinder
                
                if len(remaining) >= 2:
                    # Ensure we get integers from np.random.choice
                    selected = np.random.choice(remaining, 2, replace=False)
                    indices.extend([int(idx) for idx in selected])
                    
                    x1, x2, x3 = [self.population[idx] for idx in indices]
                    f1, f2, f3 = [self.fitness[idx] for idx in indices]
                    
                    new_position = self.quadratic_interpolation(x1, x2, x3, f1, f2, f3)
                else:
                    # Fallback if not enough individuals
                    perturbation = np.random.uniform(-0.1, 0.1, self.dim)
                    new_position = self.population[i] + perturbation
                    new_position = self.check_bounds(new_position)
                    
            # Update if position has changed
            if new_position is not None and not np.array_equal(new_position, self.population[i]):
                self.population[i] = new_position
                changed_indices.append(i)
                
        return changed_indices
        
    def optimize(self, objective_function: Callable, verbose: bool = True) -> Tuple[np.ndarray, float]:
        """
        Main optimization loop with proper evaluation management
        
        Args:
            objective_function: Function to minimize
            verbose: Whether to print progress
            
        Returns:
            Tuple of (best_position, best_fitness)
        """
        # Initialize
        self.initialize_population()
        self.evaluate_population(objective_function, evaluate_all=True)
        
        prev_pathfinder = self.population[0].copy()
        
        for iteration in range(self.max_iter):
            # Update pathfinder
            new_pathfinder = self.update_pathfinder(iteration, prev_pathfinder)
            new_pathfinder_fitness = objective_function(new_pathfinder)
            self.function_evaluations += 1
            
            if new_pathfinder_fitness < self.pathfinder_fitness:
                prev_pathfinder = self.population[0].copy()
                self.population[0] = new_pathfinder
                self.fitness[0] = new_pathfinder_fitness
                self.pathfinder_fitness = new_pathfinder_fitness
            else:
                prev_pathfinder = self.population[0].copy()
                
            # Update agents using standard PFA
            changed_indices = self.update_agents_pfa(iteration)
            
            # Evaluate only changed individuals from PFA update
            if changed_indices:
                self.evaluate_population(objective_function, evaluate_all=False, 
                                       indices=changed_indices)
            
            # Apply hybrid enhancement (QI + SSA)
            changed_indices = self.hybrid_enhancement(iteration, objective_function)
            
            # Evaluate only changed individuals from hybrid enhancement
            if changed_indices:
                self.evaluate_population(objective_function, evaluate_all=False, 
                                       indices=changed_indices)
            
            # Store best fitness
            self.best_fitness_history.append(self.pathfinder_fitness)
            
            if verbose and iteration % 100 == 0:
                print(f"Iteration {iteration}: Best fitness = {self.pathfinder_fitness:.6f}, "
                      f"Evaluations = {self.function_evaluations}")
                      
        return self.population[0], self.pathfinder_fitness

# Test functions
def sphere_function(x):
    """Sphere function for testing"""
    return np.sum(x**2)

def rosenbrock_function(x):
    """Rosenbrock function for testing"""
    return np.sum(100 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

def ackley_function(x):
    """Ackley function for testing"""
    a = 20
    b = 0.2
    c = 2 * np.pi
    d = len(x)
    
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(c * x))
    
    term1 = -a * np.exp(-b * np.sqrt(sum1 / d))
    term2 = -np.exp(sum2 / d)
    
    return term1 + term2 + a + np.exp(1)

def rastrigin_function(x):
    """Rastrigin function for testing"""
    A = 10
    n = len(x)
    return A * n + np.sum(x**2 - A * np.cos(2 * np.pi * x))

def griewank_function(x):
    """Griewank function for testing"""
    sum_part = np.sum(x**2) / 4000
    prod_part = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
    return 1 + sum_part - prod_part

# Example usage and comprehensive testing
if __name__ == "__main__":
    # Test functions dictionary
    test_functions = {
        'Sphere': sphere_function,
        'Rosenbrock': rosenbrock_function,
        'Ackley': ackley_function,
        'Rastrigin': rastrigin_function,
        'Griewank': griewank_function
    }
    
    print("QHIPFA Algorithm Testing")
    print("=" * 50)
    
    # Test parameters
    dimensions = [10, 30]
    population_size = 30
    max_iterations = 1000
    
    for dim in dimensions:
        print(f"\nTesting with {dim} dimensions:")
        print("-" * 30)
        
        for func_name, func in test_functions.items():
            print(f"\n{func_name} Function:")
            
            # Initialize QHIPFA
            qhipfa = QHIPFA(
                population_size=population_size,
                max_iterations=max_iterations,
                dimensions=dim,
                lower_bound=-100,
                upper_bound=100,
                random_seed=42  # For reproducibility
            )
            
            # Optimize
            best_pos, best_fit = qhipfa.optimize(func, verbose=False)
            
            print(f"Best fitness: {best_fit:.6e}")
            print(f"Function evaluations: {qhipfa.function_evaluations}")
            print(f"Best position (first 5): {best_pos[:5]}")
            
    # Demonstrate convergence on a single function
    print("\n" + "=" * 50)
    print("Convergence Analysis - Sphere Function (10D)")
    print("=" * 50)
    
    qhipfa = QHIPFA(
        population_size=30,
        max_iterations=500,
        dimensions=10,
        random_seed=42
    )
    
    best_pos, best_fit = qhipfa.optimize(sphere_function, verbose=True)
    
    print(f"\nFinal Results:")
    print(f"Best fitness: {best_fit:.6e}")
    print(f"Total function evaluations: {qhipfa.function_evaluations}")
    print(f"Convergence history length: {len(qhipfa.best_fitness_history)}")
    
    # Show convergence trajectory
    print(f"\nConvergence trajectory (every 50 iterations):")
    for i in range(0, len(qhipfa.best_fitness_history), 50):
        print(f"Iteration {i}: {qhipfa.best_fitness_history[i]:.6e}")
