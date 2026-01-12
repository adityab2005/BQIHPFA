import numpy as np
import pandas as pd
import random
import math
import signal
import sys
import time
import psutil
from typing import Tuple, List, Callable, Optional
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# Defines the main algorithm class.
class BinaryQHIPFA:
    # Initializes the optimizer with parameters: population_size (number of candidate solutions), max_iterations (optimization cycles), dimensions (number of features), and random_seed (for reproducibility).
    def __init__(self, 
                 population_size: int = 30,#The system includes robust error handling: Invalid or missing datasets automatically trigger creation of a synthetic dataset using make_classification() During fitness evaluation, any exception assigns a worst-case fitness value (1.0) Ensures optimization continues without crashing This improves reliability for academic experiments.
                 max_iterations: int = 100,
                 dimensions: int = 10,
                 random_seed: int = None):
        # Sets random seeds for both NumPy and Python's random module to ensure reproducible results.
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)
        # Stores the main algorithm parameters as instance variables.
        self.N = population_size
        self.max_iter = max_iterations
        self.dim = dimensions
        # Initializes placeholders for the population (2D array of binary solutions) and their fitness values (quality scores).
        self.population = None
        self.fitness = None
        # The "pathfinder" is the best solution found so far. Initialized with index 0 and worst possible fitness (infinity, since we're minimizing).
        self.pathfinder_idx = 0
        self.pathfinder_fitness = float('inf')
        # Tracks the evolution of best fitness over iterations and counts total objective function evaluations.
        self.best_fitness_history = []
        self.function_evaluations = 0
        # Stores continuous-valued representations of the pathfinder for velocity calculations (binary algorithms often maintain continuous shadow variables).
        self.prev_pathfinder_continuous = None
        self.pathfinder_continuous = None
        # Early stopping mechanism: counts iterations without significant improvement and stops if it exceeds max_stagnation.
        self.stagnation_counter = 0
        self.max_stagnation = 20
        self.min_improvement = 1e-8
        # Context variables for detailed logging: seed value, algorithm name, dataset name, start time, and current iteration.
        self._ctx_seed = -1
        self._ctx_algo = "BQIHPFA"
        self._ctx_dataset = "DATA"
        self._ctx_start_time = None
        self._ctx_iter = 0

    # Sets the run context for logging purposes, capturing metadata about the current optimization run.
    def set_run_context(self, seed:int, algo:str, dataset:str, start_time:float):
        self._ctx_seed = seed
        self._ctx_algo = algo
        self._ctx_dataset = dataset
        self._ctx_start_time = start_time
        self._ctx_iter = 0

    # Calculates elapsed time in milliseconds since optimization started.
    def _now_ms(self):
        if self._ctx_start_time is None:
            return 0
        return int((time.time() - self._ctx_start_time) * 1000)

    # Logs each fitness evaluation. sel_count counts how many features are selected (sum of 1s in the binary array).
    def _log_eval_row(self, eval_fitness_val: float, best_so_far_fitness: float, row_bits: np.ndarray):
        sel_count = int(np.sum(row_bits)) if row_bits is not None else -1
        # Appends a row to the CSV log file with: seed, algorithm name, dataset, iteration, evaluation count, best fitness so far, current fitness, selected features count, total dimensions, and timestamp.
        with open("BQIHPFA_LOG.csv", "a") as f:
            f.write("{seed},{algo},{ds},{it},{ev},{best:.8f},{fit:.8f},{sel},{dim},{ts}\n".format(
                seed=self._ctx_seed,
                algo=self._ctx_algo,
                ds=self._ctx_dataset,
                it=self._ctx_iter,
                ev=self.function_evaluations,
                best=best_so_far_fitness,
                fit=eval_fitness_val,
                sel=sel_count,
                dim=self.dim,
                ts=self._now_ms()
            ))

    # Creates a 2D array (N × dim) where each row is a random binary solution (0 or 1 for each feature).
    def initialize_population(self):
        self.population = np.random.randint(0, 2, (self.N, self.dim))
        # Initializes all fitness values to infinity (worst case for minimization).
        self.fitness = np.full(self.N, float('inf'))
        # Ensures each solution selects at least one feature by randomly setting one bit to 1 if all are 0.
        for i in range(self.N):
            if np.sum(self.population[i]) == 0:
                self.population[i][np.random.randint(0, self.dim)] = 1
        # Initializes continuous-valued shadow variables for the pathfinder between -1 and 1, and stores a copy as the previous state.
        self.pathfinder_continuous = np.random.uniform(-1, 1, self.dim)
        self.prev_pathfinder_continuous = self.pathfinder_continuous.copy()

    # Applies sigmoid function 1/1+e^(−v) to convert continuous values to probabilities. Clipping prevents numerical overflow from extreme values
    def sigmoid_transfer_function(self, v: np.ndarray) -> np.ndarray:
        v_clipped = np.clip(v, -10, 10)
        return 1.0 / (1.0 + np.exp(-v_clipped))

    # Converts continuous values to probabilities, then creates a new binary solution based on the current one.
    def apply_transfer_function(self, continuous_vector: np.ndarray, 
                                current_binary_position: np.ndarray) -> np.ndarray:
        probabilities = self.sigmoid_transfer_function(continuous_vector)
        new_position = current_binary_position.copy()
        # For each dimension, generates a random number. If it's less than the probability, flips the bit (0→1 or 1→0).
        for d in range(self.dim):
            r = np.random.random()
            if r < probabilities[d]:
                new_position[d] = 1 - new_position[d]
        # Ensures at least one feature is selected, then returns the new binary solution.
        if np.sum(new_position) == 0:
            new_position[np.random.randint(0, self.dim)] = 1
        return new_position

    # Evaluates fitness for population members. Can evaluate all members or just specified indices for efficiency.
    def evaluate_population(self, objective_function: Callable, 
                            evaluate_all: bool = True, indices: list = None):
        # If evaluating all: loops through population, calls objective function, stores fitness, increments counter, logs result. If error occurs, assigns fitness of 1.0 (bad fitness).
        if evaluate_all:
            for i in range(self.N):
                try:
                    fitness_value = objective_function(self.population[i])
                    self.fitness[i] = fitness_value
                    self.function_evaluations += 1
                    self._log_eval_row(fitness_value, self.pathfinder_fitness, self.population[i])
                except Exception as e:
                    self.fitness[i] = 1.0
                    self._log_eval_row(1.0, self.pathfinder_fitness, self.population[i])
            indices_to_check = range(self.N)
        # If evaluating specific indices only: same process but only for specified indices.
        else:
            if indices is None:
                return
            for idx in indices:
                try:
                    fitness_value = objective_function(self.population[idx])
                    self.fitness[idx] = fitness_value
                    self.function_evaluations += 1
                    self._log_eval_row(fitness_value, self.pathfinder_fitness, self.population[idx])
                except Exception as e:
                    self.fitness[idx] = 1.0
                    self._log_eval_row(1.0, self.pathfinder_fitness, self.population[idx])
            indices_to_check = indices

        # Finds the index of the solution with lowest (best) fitness.
        best_idx = int(np.argmin(self.fitness))
        # If a better solution is found, checks if improvement is significant. Resets stagnation counter if improvement is meaningful, otherwise increments it.
        if self.fitness[best_idx] < self.pathfinder_fitness:
            improvement = self.pathfinder_fitness - self.fitness[best_idx]
            if improvement > self.min_improvement:
                self.stagnation_counter = 0
            else:
                self.stagnation_counter += 1
            # Moves the best solution to position 0 (pathfinder position) by swapping, and updates pathfinder fitness.
            if best_idx != 0:
                self.population[[0, best_idx]] = self.population[[best_idx, 0]]
                self.fitness[0], self.fitness[best_idx] = self.fitness[best_idx], self.fitness[0]
            self.pathfinder_fitness = self.fitness[0]
        # If no improvement found, increments stagnation counter.
        else:
            self.stagnation_counter += 1

    # Generates random vector u2 and calculates coefficient A that decreases exponentially as iterations progress (exploration to exploitation transition).
    def update_pathfinder_binary(self, iteration: int):
        try:
            u2 = np.random.uniform(-1, 1, self.dim)
            A = u2 * np.exp(-2 * iteration / self.max_iter)
            # Calculates velocity based on the change in pathfinder's continuous representation, introducing momentum.
            r3 = np.random.random(self.dim)
            velocity = 2 * r3 * (self.pathfinder_continuous - self.prev_pathfinder_continuous)
            # Updates continuous representation by adding velocity and adaptive coefficient.
            continuous_influence = self.pathfinder_continuous + velocity + A
            # Converts continuous values to binary using transfer function, updates tracking variables, and returns new pathfinder candidate.
            new_pathfinder = self.apply_transfer_function(continuous_influence, self.population[0])
            self.prev_pathfinder_continuous = self.pathfinder_continuous.copy()
            self.pathfinder_continuous = continuous_influence
            return new_pathfinder
        # If error occurs, returns current pathfinder unchanged.
        except Exception as e:
            return self.population[0].copy()

    # Updates agents using Pathfinder Algorithm (PFA) mechanism. Tracks which agents changed.
    def update_agents_pfa_binary(self, iteration: int):
        changed_indices = []
        # Updates up to 10 agents (or all if population is smaller), starting from index 1 (skipping pathfinder at 0).
        for i in range(1, min(self.N, 10)):
            # Generates random coefficients a and b between 1 and 2.
            try:
                a = np.random.uniform(1, 2)
                b = np.random.uniform(1, 2)
                # Selects a random agent j different from current agent i for interaction.
                j = np.random.randint(0, self.N)
                while j == i:
                    j = np.random.randint(0, self.N)
                # Calculates Hamming distance D_ij (number of differing bits) between agents i and j, then computes adaptive noise e that decreases over iterations.
                u1 = np.random.uniform(-1, 1, self.dim)
                D_ij = np.sum(self.population[i] != self.population[j])
                e = (1 - iteration / self.max_iter) * u1 * D_ij
                # Generates random vectors and scales them by coefficients a and b.
                r1 = np.random.random(self.dim)
                r2 = np.random.random(self.dim)
                R1 = a * r1
                R2 = b * r2
                # Converts binary positions to continuous values in range [-1, 1] by mapping 0→-1 and 1→1.
                X_i_cont = self.population[i].astype(float) * 2 - 1
                X_j_cont = self.population[j].astype(float) * 2 - 1
                X_pf_cont = self.population[0].astype(float) * 2 - 1
                # Calculates movement: current position + attraction to random agent j + attraction to pathfinder + noise. This is the core PFA update equation.
                continuous_influence = (X_i_cont + 
                                        R1 * (X_j_cont - X_i_cont) +
                                        R2 * (X_pf_cont - X_i_cont) + e)
                # Converts continuous influence to binary solution.
                new_position = self.apply_transfer_function(continuous_influence, self.population[i])
                # If the solution changed, updates it and adds index to changed list.
                if not np.array_equal(new_position, self.population[i]):
                    self.population[i] = new_position
                    changed_indices.append(i)
            # Catches errors and continues. Returns list of indices that changed.
            except Exception as e:
                continue
        return changed_indices

    # Applies hybrid enhancements inspired by other algorithms. Processes up to 5 agents.
    def hybrid_enhancement_binary(self, iteration: int, objective_function: Callable):
        changed_indices = []
        agents_to_process = min(self.N, 5)
        # First half of agents use one strategy, second half uses another.
        for i in range(agents_to_process):
            try:
                new_position = None
                if i < agents_to_process // 2:
                    # Calculates coefficient c1 that decreases non-linearly over iterations (Salp Swarm Algorithm inspired).
                    c1 = 2 * np.exp(-4 * (iteration / self.max_iter) ** 2)
                    # Treats pathfinder as "food source" and initializes influence vector.
                    food_cont = self.population[0].astype(float) * 2 - 1
                    continuous_influence = np.zeros(self.dim)
                    # For each dimension, randomly decides whether to add or subtract from food position, scaled by c1.
                    for d in range(self.dim):
                        c2 = np.random.random()
                        c3 = np.random.random()
                        if c3 >= 0.5:
                            continuous_influence[d] = food_cont[d] + c1 * (c2 * 2 - 1)
                        else:
                            continuous_influence[d] = food_cont[d] - c1 * (c2 * 2 - 1)
                    # Converts to binary.
                    new_position = self.apply_transfer_function(continuous_influence, self.population[i])
                # Second strategy: selects pathfinder and 2 random agents (if population is large enough).
                else:
                    if self.N >= 3:
                        indices = [0]
                        remaining = list(range(1, self.N))
                        if len(remaining) >= 2:
                            selected = np.random.choice(remaining, 2, replace=False)
                            indices.extend([int(idx) for idx in selected])
                            # Applies majority voting: if at least 2 of 3 selected agents have bit=1, set to 1, otherwise 0.
                            new_position = self.population[i].copy()
                            for d in range(self.dim):
                                votes = sum(self.population[idx][d] for idx in indices)
                                new_position[d] = 1 if votes >= 2 else 0
                            # With 10% probability, randomly flips one bit for diversity.
                            if np.random.random() < 0.1:
                                flip_idx = np.random.randint(0, self.dim)
                                new_position[flip_idx] = 1 - new_position[flip_idx]
                            # Ensures at least one feature is selected.
                            if np.sum(new_position) == 0:
                                new_position[np.random.randint(0, self.dim)] = 1
                # Updates population if solution changed, catches errors, returns changed indices.
                if new_position is not None and not np.array_equal(new_position, self.population[i]):
                    self.population[i] = new_position
                    changed_indices.append(i)
            except Exception as e:
                continue
        return changed_indices

    # Returns True if algorithm should stop early: either stagnation limit reached or fitness is nearly zero (perfect solution).
    def check_convergence(self):
        return (self.stagnation_counter >= self.max_stagnation or 
                self.pathfinder_fitness < 1e-6)

    # Defines handler for Ctrl+C interrupt to gracefully exit and display current results.
    def optimize(self, objective_function: Callable, verbose: bool = True) -> Tuple[np.ndarray, float]:
        def signal_handler(sig, frame):
            print(f"\nOptimization interrupted at iteration {iteration}")
            print(f"Best fitness so far: {self.pathfinder_fitness:.6f}")
            sys.exit(0)
        signal.signal(signal.SIGINT, signal_handler)

        # Initializes population and evaluates all initial solutions.
        try:
            self.initialize_population()
            self._ctx_iter = 0
            self.evaluate_population(objective_function, evaluate_all=True)

            # Main optimization loop.
            for iteration in range(self.max_iter):
                self._ctx_iter = iteration + 1

                # Checks for early stopping.
                if self.check_convergence():
                    if verbose:
                        print(f"Converged early at iteration {iteration}")
                    break

                # Updates and evaluates new pathfinder candidate.
                new_pathfinder = self.update_pathfinder_binary(iteration)
                new_pathfinder_fitness = objective_function(new_pathfinder)
                self.function_evaluations += 1
                self._log_eval_row(new_pathfinder_fitness, self.pathfinder_fitness, new_pathfinder)
                # If new pathfinder is better, replaces current pathfinder.
                if new_pathfinder_fitness < self.pathfinder_fitness:
                    self.population[0] = new_pathfinder
                    self.fitness[0] = new_pathfinder_fitness
                    self.pathfinder_fitness = new_pathfinder_fitness
                
                # Updates agents using PFA mechanism and evaluates only changed solutions.
                changed_indices = self.update_agents_pfa_binary(iteration)
                if changed_indices:
                    self.evaluate_population(objective_function, evaluate_all=False, indices=changed_indices)
                # Applies hybrid enhancements and evaluates changed solutions.
                changed_indices = self.hybrid_enhancement_binary(iteration, objective_function)
                if changed_indices:
                    self.evaluate_population(objective_function, evaluate_all=False, indices=changed_indices)

                # Records best fitness for this iteration.
                self.best_fitness_history.append(self.pathfinder_fitness)

                # Prints progress every 10 iterations if verbose mode is on.
                if verbose and iteration % 10 == 0:
                    num_selected = int(np.sum(self.population[0]))
                    print(f"Iteration {iteration}: Best fitness = {self.pathfinder_fitness:.6f}, "
                          f"Selected features = {num_selected}/{self.dim}, "
                          f"Evaluations = {self.function_evaluations}")
        # Handles interrupts and errors gracefully.
        except KeyboardInterrupt:
            print(f"\nOptimization interrupted by user at iteration {iteration}")
        except Exception as e:
            print(f"Error during optimization: {e}")
        # Returns best solution found and its fitness.
        return self.population[0], self.pathfinder_fitness


# ---------- data loading ----------
# Loads CSV file into pandas DataFrame.
def load_dataset_from_csv(filepath: str = 'dataset.csv'):
    try:
        df = pd.read_csv(filepath)
        # Validates that dataset has at least 2 columns (features + target).
        if df.shape[1] < 2:
            raise ValueError(f"Dataset must have at least 2 columns (features + target). "
                             f"Found only {df.shape[1]} columns.")
        # Separates features (all columns except last) from target (last column), extracts feature names.
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        feature_names = list(df.columns[:-1])
        # Checks for missing values and removes rows with NaN if found.
        if pd.isnull(df).any().any():
            df_clean = df.dropna()
            X = df_clean.iloc[:, :-1].values
            y = df_clean.iloc[:, -1].values
        # Standardizes features to zero mean and unit variance for better ML performance.
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        # If target is text or has ≤20 unique values, encodes it as integers.
        if y.dtype == 'object' or len(np.unique(y)) <= 20:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = le.fit_transform(y)
        # Returns processed data or raises appropriate error.
        return X_scaled, y, feature_names
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file '{filepath}' not found.")
    except Exception as e:
        raise Exception(f"Error loading dataset: {str(e)}")


# ---------- runner ----------
# Main testing function that orchestrates the entire process.
def test_binary_qhipfa_dynamic_csv():
    print("Binary QHIPFA Feature Selection - Dynamic CSV Dataset")
    print("=" * 60)
    # Loads dataset and splits into 70% training, 30% testing. stratify=y maintains class proportions.
    try:
        X_scaled, y, feature_names = load_dataset_from_csv('dataset.csv')
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )
        # Defines fitness function. Finds indices where bit=1 (selected features). Returns worst fitness if no features selected.
        def feature_selection_fitness(binary_solution):
            try:
                selected_indices = np.where(binary_solution == 1)[0]
                if len(selected_indices) == 0:
                    return 1.0
                # Creates training data with only selected features.
                X_selected = X_train[:, selected_indices]
                # Penalty for selecting too many features (>20): returns mediocre fitness.
                if X_selected.shape[1] > 20:
                    return 0.8 + 0.2 * (len(selected_indices) / len(binary_solution))
                # Creates Random Forest with 10 trees, performs 2-fold cross-validation, calculates mean accuracy.
                classifier = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
                cv_scores = cross_val_score(classifier, X_selected, y_train, cv=2, scoring='accuracy')
                accuracy = np.mean(cv_scores)
                # Calculates fitness as weighted sum: 99% error rate (1 - accuracy) + 1% feature ratio. Lower is better (we want high accuracy with few features).
                alpha = 0.99
                beta = 0.01
                feature_ratio = len(selected_indices) / len(binary_solution)
                fitness = alpha * (1 - accuracy) + beta * feature_ratio
                return fitness
            # Returns worst fitness on error.
            except Exception as e:
                return 1.0

        # Creates new log file with header row.
        with open("BQIHPFA_LOG.csv", "w") as f:
            f.write("seed,algo,dataset,iter,eval,best,fitness,sel,dim,ts_ms\n")

        # Gets current memory usage in megabytes.
        process = psutil.Process()
        mem_before = process.memory_info().rss / (1024 * 1024)  # MB

        # Records start time, creates optimizer with 20 solutions, 50 iterations, sets logging context.
        start_time = time.time()
        binary_qhipfa = BinaryQHIPFA(
            population_size=20,
            max_iterations=50,
            dimensions=X_train.shape[1],
            random_seed=42
        )
        binary_qhipfa.set_run_context(seed=42, algo="BQIHPFA", dataset="dataset", start_time=start_time)

        # Runs optimization and records end time.
        best_features, best_fitness = binary_qhipfa.optimize(
            feature_selection_fitness, verbose=True
        )
        end_time = time.time()

        # Measures memory after optimization.
        mem_after = process.memory_info().rss / (1024 * 1024)  # MB
        peak_memory_mb = max(mem_before, mem_after)

        # Extracts selected feature indices and their names.
        selected_indices = np.where(best_features == 1)[0]
        selected_feature_names = [feature_names[i] for i in selected_indices]

        # Trains final model with 100 trees on selected features, evaluates on both training and test sets.
        if len(selected_indices) > 0:
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            classifier.fit(X_train[:, selected_indices], y_train)
            train_accuracy = classifier.score(X_train[:, selected_indices], y_train)
            test_accuracy = classifier.score(X_test[:, selected_indices], y_test)
        else:
            train_accuracy = 0.0
            test_accuracy = 0.0

        # Prints comprehensive results including time, memory, fitness, number of selected features, accuracy, and feature names.
        print("\n" + "=" * 60)
        print("OPTIMIZATION RESULTS")
        print("=" * 60)
        print(f"Optimization time: {end_time - start_time:.2f} seconds")
        print(f"Peak memory usage: {peak_memory_mb:.2f} MB")
        print(f"Best fitness: {best_fitness:.6f}")
        print(f"Selected features: {len(selected_indices)}/{X_train.shape[1]}")
        print(f"Feature reduction: {(1 - len(selected_indices)/X_train.shape[1])*100:.1f}%")
        print(f"Training accuracy: {train_accuracy:.4f}")
        print(f"Total function evaluations: {binary_qhipfa.function_evaluations}")
        print(f"\nSelected Features:")
        if len(selected_feature_names) > 0:
            for i, name in enumerate(selected_feature_names):
                print(f"  {i+1}. {name}")
        else:
            print("  No features selected")
        print(f"\nSelected Feature Indices: {selected_indices.tolist()}")

        # Returns all important results.
        return binary_qhipfa, best_features, selected_indices, selected_feature_names

    # If error occurs (e.g., no dataset file), creates sample dataset.
    except Exception as e:
        print(f"Error: {e}")
        print("\nCreating a sample dataset for demonstration...")
        create_sample_dataset()
        return None, None, None, None

# Creates synthetic classification dataset with 200 samples, 15 features (8 informative, 3 redundant).
def create_sample_dataset():
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=200,
        n_features=15,
        n_informative=8,
        n_redundant=3,
        n_clusters_per_class=1,
        random_state=42
    )
    # Creates feature names, builds DataFrame, saves to CSV.
    feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    df.to_csv('dataset.csv', index=False)
    print("Sample dataset 'dataset.csv' created successfully!")

# Entry point: runs test function, checks if successful, prints final status.
if __name__ == "__main__":
    result = test_binary_qhipfa_dynamic_csv()
    if result[0] is not None:
        binary_qhipfa, best_features, selected_indices, selected_feature_names = result
        print(f"\nOptimization completed successfully!")
    else:
        print(f"\nOptimization failed. Please check the dataset and try again.")
