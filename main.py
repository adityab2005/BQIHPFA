import numpy as np
import pandas as pd  
import random
import math
import signal
import sys
from typing import Tuple, List, Callable, Optional
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import time

class BinaryQHIPFA:
    def __init__(self, 
                 population_size: int = 30,
                 max_iterations: int = 100,
                 dimensions: int = 10,
                 random_seed: int = None):
        """
        Binary QHIPFA optimizer for discrete optimization problems
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)
            
        self.N = population_size
        self.max_iter = max_iterations
        self.dim = dimensions
        self.population = None
        self.fitness = None
        self.pathfinder_idx = 0
        self.pathfinder_fitness = float('inf')
        self.best_fitness_history = []
        self.function_evaluations = 0
        
        # Continuous representations for pathfinder dynamics
        self.prev_pathfinder_continuous = None
        self.pathfinder_continuous = None
        
        # Add convergence tracking
        self.stagnation_counter = 0
        self.max_stagnation = 20
        self.min_improvement = 1e-8
        
    def initialize_population(self):
        """Initialize random binary population"""
        self.population = np.random.randint(0, 2, (self.N, self.dim))
        self.fitness = np.full(self.N, float('inf'))
        
        # Ensure at least one feature is selected in each individual
        for i in range(self.N):
            if np.sum(self.population[i]) == 0:
                self.population[i][np.random.randint(0, self.dim)] = 1
        
        # Initialize continuous representations
        self.pathfinder_continuous = np.random.uniform(-1, 1, self.dim)
        self.prev_pathfinder_continuous = self.pathfinder_continuous.copy()
        
    def sigmoid_transfer_function(self, v: np.ndarray) -> np.ndarray:
        """S-shaped sigmoid transfer function"""
        v_clipped = np.clip(v, -10, 10)
        return 1.0 / (1.0 + np.exp(-v_clipped))
        
    def apply_transfer_function(self, continuous_vector: np.ndarray, 
                               current_binary_position: np.ndarray) -> np.ndarray:
        """Apply transfer function with safety checks"""
        probabilities = self.sigmoid_transfer_function(continuous_vector)
        new_position = current_binary_position.copy()
        
        for d in range(self.dim):
            r = np.random.random()
            if r < probabilities[d]:
                new_position[d] = 1 - new_position[d]
                
        # Ensure at least one feature is selected
        if np.sum(new_position) == 0:
            new_position[np.random.randint(0, self.dim)] = 1
            
        return new_position
        
    def evaluate_population(self, objective_function: Callable, 
                          evaluate_all: bool = True, indices: list = None):
        """Efficient fitness evaluation with timeout protection"""
        if evaluate_all:
            for i in range(self.N):
                try:
                    self.fitness[i] = objective_function(self.population[i])
                    self.function_evaluations += 1
                except Exception as e:
                    print(f"Error evaluating individual {i}: {e}")
                    self.fitness[i] = 1.0
                    
            indices_to_check = range(self.N)
        else:
            if indices is None:
                return
            for idx in indices:
                try:
                    self.fitness[idx] = objective_function(self.population[idx])
                    self.function_evaluations += 1
                except Exception as e:
                    print(f"Error evaluating individual {idx}: {e}")
                    self.fitness[idx] = 1.0
            indices_to_check = indices
            
        # Update pathfinder
        best_idx = np.argmin(self.fitness)
        if self.fitness[best_idx] < self.pathfinder_fitness:
            improvement = self.pathfinder_fitness - self.fitness[best_idx]
            if improvement > self.min_improvement:
                self.stagnation_counter = 0
            else:
                self.stagnation_counter += 1
                
            if best_idx != 0:
                self.population[[0, best_idx]] = self.population[[best_idx, 0]]
                self.fitness[0], self.fitness[best_idx] = self.fitness[best_idx], self.fitness[0]
            
            self.pathfinder_fitness = self.fitness[0]
        else:
            self.stagnation_counter += 1
            
    def update_pathfinder_binary(self, iteration: int):
        """Update pathfinder with safety checks"""
        try:
            u2 = np.random.uniform(-1, 1, self.dim)
            A = u2 * np.exp(-2 * iteration / self.max_iter)
            
            r3 = np.random.random(self.dim)
            
            velocity = 2 * r3 * (self.pathfinder_continuous - self.prev_pathfinder_continuous)
            continuous_influence = self.pathfinder_continuous + velocity + A
            
            new_pathfinder = self.apply_transfer_function(continuous_influence, self.population[0])
            
            self.prev_pathfinder_continuous = self.pathfinder_continuous.copy()
            self.pathfinder_continuous = continuous_influence
            
            return new_pathfinder
        except Exception as e:
            print(f"Error in pathfinder update: {e}")
            return self.population[0].copy()
            
    def update_agents_pfa_binary(self, iteration: int):
        """Update agents with safety checks"""
        changed_indices = []
        
        for i in range(1, min(self.N, 10)):
            try:
                a = np.random.uniform(1, 2)
                b = np.random.uniform(1, 2)
                
                j = np.random.randint(0, self.N)
                while j == i:
                    j = np.random.randint(0, self.N)
                    
                u1 = np.random.uniform(-1, 1, self.dim)
                D_ij = np.sum(self.population[i] != self.population[j])
                e = (1 - iteration / self.max_iter) * u1 * D_ij
                
                r1 = np.random.random(self.dim)
                r2 = np.random.random(self.dim)
                R1 = a * r1
                R2 = b * r2
                
                X_i_cont = self.population[i].astype(float) * 2 - 1
                X_j_cont = self.population[j].astype(float) * 2 - 1
                X_pf_cont = self.population[0].astype(float) * 2 - 1
                
                continuous_influence = (X_i_cont + 
                                      R1 * (X_j_cont - X_i_cont) +
                                      R2 * (X_pf_cont - X_i_cont) + e)
                
                new_position = self.apply_transfer_function(continuous_influence, self.population[i])
                
                if not np.array_equal(new_position, self.population[i]):
                    self.population[i] = new_position
                    changed_indices.append(i)
            except Exception as e:
                print(f"Error updating agent {i}: {e}")
                continue
                
        return changed_indices
        
    def hybrid_enhancement_binary(self, iteration: int, objective_function: Callable):
        """Apply hybrid enhancement with safety checks"""
        changed_indices = []
        
        agents_to_process = min(self.N, 5)
        
        for i in range(agents_to_process):
            try:
                new_position = None
                
                if i < agents_to_process // 2:
                    # SSA update
                    c1 = 2 * np.exp(-4 * (iteration / self.max_iter) ** 2)
                    food_cont = self.population[0].astype(float) * 2 - 1
                    
                    continuous_influence = np.zeros(self.dim)
                    for d in range(self.dim):
                        c2 = np.random.random()
                        c3 = np.random.random()
                        
                        if c3 >= 0.5:
                            continuous_influence[d] = food_cont[d] + c1 * (c2 * 2 - 1)
                        else:
                            continuous_influence[d] = food_cont[d] - c1 * (c2 * 2 - 1)
                            
                    new_position = self.apply_transfer_function(continuous_influence, self.population[i])
                    
                else:
                    # QI update (simplified)
                    if self.N >= 3:
                        indices = [0]
                        remaining = list(range(1, self.N))
                        if len(remaining) >= 2:
                            selected = np.random.choice(remaining, 2, replace=False)
                            indices.extend([int(idx) for idx in selected])
                            
                            new_position = self.population[i].copy()
                            for d in range(self.dim):
                                votes = sum(self.population[idx][d] for idx in indices)
                                if votes >= 2:
                                    new_position[d] = 1
                                else:
                                    new_position[d] = 0
                                    
                            if np.random.random() < 0.1:
                                flip_idx = np.random.randint(0, self.dim)
                                new_position[flip_idx] = 1 - new_position[flip_idx]
                                
                            if np.sum(new_position) == 0:
                                new_position[np.random.randint(0, self.dim)] = 1
                                
                if new_position is not None and not np.array_equal(new_position, self.population[i]):
                    self.population[i] = new_position
                    changed_indices.append(i)
                    
            except Exception as e:
                print(f"Error in hybrid enhancement for agent {i}: {e}")
                continue
                
        return changed_indices
        
    def check_convergence(self):
        """Check if algorithm should terminate early"""
        return (self.stagnation_counter >= self.max_stagnation or 
                self.pathfinder_fitness < 1e-6)
        
    def optimize(self, objective_function: Callable, verbose: bool = True) -> Tuple[np.ndarray, float]:
        """Main optimization loop with timeout protection"""
        
        def signal_handler(sig, frame):
            print(f"\nOptimization interrupted at iteration {iteration}")
            print(f"Best fitness so far: {self.pathfinder_fitness:.6f}")
            sys.exit(0)
            
        signal.signal(signal.SIGINT, signal_handler)
        
        try:
            self.initialize_population()
            self.evaluate_population(objective_function, evaluate_all=True)
            
            for iteration in range(self.max_iter):
                if self.check_convergence():
                    if verbose:
                        print(f"Converged early at iteration {iteration}")
                    break
                
                new_pathfinder = self.update_pathfinder_binary(iteration)
                new_pathfinder_fitness = objective_function(new_pathfinder)
                self.function_evaluations += 1
                
                if new_pathfinder_fitness < self.pathfinder_fitness:
                    self.population[0] = new_pathfinder
                    self.fitness[0] = new_pathfinder_fitness
                    self.pathfinder_fitness = new_pathfinder_fitness
                    
                changed_indices = self.update_agents_pfa_binary(iteration)
                if changed_indices:
                    self.evaluate_population(objective_function, evaluate_all=False, 
                                           indices=changed_indices)
                
                changed_indices = self.hybrid_enhancement_binary(iteration, objective_function)
                if changed_indices:
                    self.evaluate_population(objective_function, evaluate_all=False, 
                                           indices=changed_indices)
                
                self.best_fitness_history.append(self.pathfinder_fitness)
                
                if verbose and iteration % 10 == 0:
                    num_selected = np.sum(self.population[0])
                    print(f"Iteration {iteration}: Best fitness = {self.pathfinder_fitness:.6f}, "
                          f"Selected features = {num_selected}/{self.dim}, "
                          f"Evaluations = {self.function_evaluations}")
                    
        except KeyboardInterrupt:
            print(f"\nOptimization interrupted by user at iteration {iteration}")
        except Exception as e:
            print(f"Error during optimization: {e}")
            
        return self.population[0], self.pathfinder_fitness

def load_dataset_from_csv(filepath: str = 'dataset.csv'):
    """
    Load dataset from CSV file with robust error handling
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        Tuple of (X_scaled, y, feature_names)
    """
    try:
        # Load the dataset
        df = pd.read_csv(filepath)
        
        # Check if dataset has at least 2 columns
        if df.shape[1] < 2:
            raise ValueError(f"Dataset must have at least 2 columns (features + target). "
                           f"Found only {df.shape[1]} columns.")
        
        print(f"Dataset loaded successfully!")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Split features and target
        X = df.iloc[:, :-1].values  # All columns except the last
        y = df.iloc[:, -1].values   # Last column as target
        
        # Get feature names for reporting
        feature_names = list(df.columns[:-1])
        target_name = df.columns[-1]
        
        print(f"Features: {len(feature_names)} columns")
        print(f"Target: '{target_name}'")
        print(f"Samples: {len(y)}")
        
        # Check for missing values
        if pd.isnull(df).any().any():
            print("Warning: Dataset contains missing values. They will be handled by dropping rows.")
            df_clean = df.dropna()
            X = df_clean.iloc[:, :-1].values
            y = df_clean.iloc[:, -1].values
            print(f"After removing missing values: {X.shape[0]} samples")
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        print(f"Features standardized using StandardScaler")
        
        # Handle target encoding if it's categorical
        if y.dtype == 'object' or len(np.unique(y)) <= 20:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
            print(f"Target encoded: {dict(zip(le.classes_, range(len(le.classes_))))}")
            y = y_encoded
        
        print(f"Target classes: {np.unique(y)}")
        
        return X_scaled, y, feature_names
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file '{filepath}' not found. "
                              f"Please ensure the file exists in the current directory.")
    except Exception as e:
        raise Exception(f"Error loading dataset: {str(e)}")

def test_binary_qhipfa_dynamic_csv():
    """Test Binary QHIPFA on any dataset from CSV file"""
    
    print("Binary QHIPFA Feature Selection - Dynamic CSV Dataset")
    print("=" * 60)
    
    try:
        # Load dataset dynamically from CSV
        X_scaled, y, feature_names = load_dataset_from_csv('dataset.csv')
        
        # Split data for validation
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        
        print(f"\nTraining set: {X_train.shape}")
        print(f"Test set: {X_test.shape}")
        
        # Define fitness function for feature selection
        def feature_selection_fitness(binary_solution):
            """
            Fitness function combining classification accuracy and feature reduction
            """
            try:
                selected_indices = np.where(binary_solution == 1)[0]
                
                if len(selected_indices) == 0:
                    return 1.0
                    
                # Extract selected features
                X_selected = X_train[:, selected_indices]
                
                # Quick validation to prevent overfitting
                if X_selected.shape[1] > 20:
                    return 0.8 + 0.2 * (len(selected_indices) / len(binary_solution))
                
                # Calculate accuracy with reduced CV folds
                classifier = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
                cv_scores = cross_val_score(classifier, X_selected, y_train, cv=2, scoring='accuracy')
                accuracy = np.mean(cv_scores)
                
                # Fitness function: balance accuracy and feature reduction
                alpha = 0.99  # Weight for classification accuracy
                beta = 0.01   # Weight for feature reduction
                feature_ratio = len(selected_indices) / len(binary_solution)
                fitness = alpha * (1 - accuracy) + beta * feature_ratio
                
                return fitness
                
            except Exception as e:
                print(f"Error in fitness evaluation: {e}")
                return 1.0
        
        # Apply Binary QHIPFA
        start_time = time.time()
        
        binary_qhipfa = BinaryQHIPFA(
            population_size=20,
            max_iterations=50,
            dimensions=X_train.shape[1],
            random_seed=42
        )
        
        best_features, best_fitness = binary_qhipfa.optimize(
            feature_selection_fitness, verbose=True
        )
        
        end_time = time.time()
        
        # Analyze results
        selected_indices = np.where(best_features == 1)[0]
        selected_feature_names = [feature_names[i] for i in selected_indices]
        
        # Test final performance on validation set
        if len(selected_indices) > 0:
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            classifier.fit(X_train[:, selected_indices], y_train)
            
            # Training accuracy
            train_accuracy = classifier.score(X_train[:, selected_indices], y_train)
            # Test accuracy
            test_accuracy = classifier.score(X_test[:, selected_indices], y_test)
        else:
            train_accuracy = 0.0
            test_accuracy = 0.0
        
        print(f"\n" + "=" * 60)
        print(f"OPTIMIZATION RESULTS")
        print(f"=" * 60)
        print(f"Optimization time: {end_time - start_time:.2f} seconds")
        print(f"Best fitness: {best_fitness:.6f}")
        print(f"Selected features: {len(selected_indices)}/{X_train.shape[1]}")
        print(f"Feature reduction: {(1 - len(selected_indices)/X_train.shape[1])*100:.1f}%")
        print(f"Training accuracy: {train_accuracy:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Total function evaluations: {binary_qhipfa.function_evaluations}")
        
        print(f"\nSelected Features:")
        if len(selected_feature_names) > 0:
            for i, name in enumerate(selected_feature_names):
                print(f"  {i+1}. {name}")
        else:
            print("  No features selected")
        
        print(f"\nSelected Feature Indices: {selected_indices.tolist()}")
        
        return binary_qhipfa, best_features, selected_indices, selected_feature_names
        
    except Exception as e:
        print(f"Error: {e}")
        print("\nTips:")
        print("1. Ensure 'dataset.csv' exists in the current directory")
        print("2. Make sure the CSV has at least 2 columns (features + target)")
        print("3. The last column should be the target variable")
        print("4. The CSV should have proper headers")
        
        # Create a sample dataset for demonstration
        print("\nCreating a sample dataset for demonstration...")
        create_sample_dataset()
        return None, None, None, None

def create_sample_dataset():
    """Create a sample dataset for demonstration"""
    from sklearn.datasets import make_classification
    
    # Generate a sample classification dataset
    X, y = make_classification(
        n_samples=200,
        n_features=15,
        n_informative=8,
        n_redundant=3,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Create feature names
    feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    # Save to CSV
    df.to_csv('dataset.csv', index=False)
    print("Sample dataset 'dataset.csv' created successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"Features: {feature_names}")
    print("You can now run the optimizer again.")

if __name__ == "__main__":
    # Test with dynamic CSV loading
    result = test_binary_qhipfa_dynamic_csv()
    
    if result[0] is not None:
        binary_qhipfa, best_features, selected_indices, selected_feature_names = result
        print(f"\nOptimization completed successfully!")
    else:
        print(f"\nOptimization failed. Please check the dataset and try again.")
