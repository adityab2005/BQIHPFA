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


class BinaryQHIPFA:
    def __init__(self, 
                 population_size: int = 30,
                 max_iterations: int = 100,
                 dimensions: int = 10,
                 random_seed: int = None):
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
        self.prev_pathfinder_continuous = None
        self.pathfinder_continuous = None
        self.stagnation_counter = 0
        self.max_stagnation = 20
        self.min_improvement = 1e-8
        
        # NEW: Expose current iteration for adaptive alpha
        self.current_iteration = 0
        
        # run-context logging
        self._ctx_seed = -1
        self._ctx_algo = "BQIHPFA"
        self._ctx_dataset = "DATA"
        self._ctx_start_time = None
        self._ctx_iter = 0

    def set_run_context(self, seed:int, algo:str, dataset:str, start_time:float):
        self._ctx_seed = seed
        self._ctx_algo = algo
        self._ctx_dataset = dataset
        self._ctx_start_time = start_time
        self._ctx_iter = 0

    def _now_ms(self):
        if self._ctx_start_time is None:
            return 0
        return int((time.time() - self._ctx_start_time) * 1000)

    def _log_eval_row(self, eval_fitness_val: float, best_so_far_fitness: float, row_bits: np.ndarray):
        sel_count = int(np.sum(row_bits)) if row_bits is not None else -1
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

    def initialize_population(self):
        self.population = np.random.randint(0, 2, (self.N, self.dim))
        self.fitness = np.full(self.N, float('inf'))
        for i in range(self.N):
            if np.sum(self.population[i]) == 0:
                self.population[i][np.random.randint(0, self.dim)] = 1
        self.pathfinder_continuous = np.random.uniform(-1, 1, self.dim)
        self.prev_pathfinder_continuous = self.pathfinder_continuous.copy()

    def sigmoid_transfer_function(self, v: np.ndarray) -> np.ndarray:
        v_clipped = np.clip(v, -10, 10)
        return 1.0 / (1.0 + np.exp(-v_clipped))

    def apply_transfer_function(self, continuous_vector: np.ndarray, 
                                current_binary_position: np.ndarray) -> np.ndarray:
        probabilities = self.sigmoid_transfer_function(continuous_vector)
        new_position = current_binary_position.copy()
        for d in range(self.dim):
            r = np.random.random()
            if r < probabilities[d]:
                new_position[d] = 1 - new_position[d]
        if np.sum(new_position) == 0:
            new_position[np.random.randint(0, self.dim)] = 1
        return new_position

    def evaluate_population(self, objective_function: Callable, 
                            evaluate_all: bool = True, indices: list = None):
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

        best_idx = int(np.argmin(self.fitness))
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
            return self.population[0].copy()

    def update_agents_pfa_binary(self, iteration: int):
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
                continue
        return changed_indices

    def hybrid_enhancement_binary(self, iteration: int, objective_function: Callable):
        changed_indices = []
        agents_to_process = min(self.N, 5)
        for i in range(agents_to_process):
            try:
                new_position = None
                if i < agents_to_process // 2:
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
                    if self.N >= 3:
                        indices = [0]
                        remaining = list(range(1, self.N))
                        if len(remaining) >= 2:
                            selected = np.random.choice(remaining, 2, replace=False)
                            indices.extend([int(idx) for idx in selected])
                            new_position = self.population[i].copy()
                            for d in range(self.dim):
                                votes = sum(self.population[idx][d] for idx in indices)
                                new_position[d] = 1 if votes >= 2 else 0
                            if np.random.random() < 0.1:
                                flip_idx = np.random.randint(0, self.dim)
                                new_position[flip_idx] = 1 - new_position[flip_idx]
                            if np.sum(new_position) == 0:
                                new_position[np.random.randint(0, self.dim)] = 1
                if new_position is not None and not np.array_equal(new_position, self.population[i]):
                    self.population[i] = new_position
                    changed_indices.append(i)
            except Exception as e:
                continue
        return changed_indices

    def check_convergence(self):
        return (self.stagnation_counter >= self.max_stagnation or 
                self.pathfinder_fitness < 1e-6)

    def optimize(self, objective_function: Callable, verbose: bool = True) -> Tuple[np.ndarray, float]:
        def signal_handler(sig, frame):
            print(f"\nOptimization interrupted at iteration {iteration}")
            print(f"Best fitness so far: {self.pathfinder_fitness:.6f}")
            sys.exit(0)
        signal.signal(signal.SIGINT, signal_handler)

        try:
            self.initialize_population()
            self._ctx_iter = 0
            self.current_iteration = 0  # NEW: Initialize
            self.evaluate_population(objective_function, evaluate_all=True)

            for iteration in range(self.max_iter):
                self.current_iteration = iteration  # NEW: Update for adaptive alpha
                self._ctx_iter = iteration + 1

                if self.check_convergence():
                    if verbose:
                        print(f"Converged early at iteration {iteration}")
                    break

                # Update pathfinder
                new_pathfinder = self.update_pathfinder_binary(iteration)
                new_pathfinder_fitness = objective_function(new_pathfinder)
                self.function_evaluations += 1
                self._log_eval_row(new_pathfinder_fitness, self.pathfinder_fitness, new_pathfinder)
                if new_pathfinder_fitness < self.pathfinder_fitness:
                    self.population[0] = new_pathfinder
                    self.fitness[0] = new_pathfinder_fitness
                    self.pathfinder_fitness = new_pathfinder_fitness

                # Update agents (two phases) and evaluate only changed
                changed_indices = self.update_agents_pfa_binary(iteration)
                if changed_indices:
                    self.evaluate_population(objective_function, evaluate_all=False, indices=changed_indices)
                changed_indices = self.hybrid_enhancement_binary(iteration, objective_function)
                if changed_indices:
                    self.evaluate_population(objective_function, evaluate_all=False, indices=changed_indices)

                self.best_fitness_history.append(self.pathfinder_fitness)

                if verbose and iteration % 10 == 0:
                    num_selected = int(np.sum(self.population[0]))
                    print(f"Iteration {iteration}: Best fitness = {self.pathfinder_fitness:.6f}, "
                          f"Selected features = {num_selected}/{self.dim}, "
                          f"Evaluations = {self.function_evaluations}")

        except KeyboardInterrupt:
            print(f"\nOptimization interrupted by user at iteration {iteration}")
        except Exception as e:
            print(f"Error during optimization: {e}")

        return self.population[0], self.pathfinder_fitness


# ---------- NEW: Adaptive Alpha Function ----------
def adaptive_alpha_hybrid(iteration, max_iter, selected_count, total_features, 
                          stagnation_counter, max_stagnation):
    """
    Hybrid adaptive α combining iteration-based annealing, feature-count awareness,
    and stagnation response for robust exploration-exploitation balance.
    """
    # Component 1: Time-based linear annealing (0.95 → 0.99)
    t_ratio = iteration / max(max_iter, 1)
    alpha_time = 0.95 + 0.04 * t_ratio
    
    # Component 2: Feature-count-based adjustment (target ~30% retention)
    current_ratio = selected_count / max(total_features, 1)
    target_ratio = 0.30
    deviation = abs(current_ratio - target_ratio)
    alpha_feature = 0.99 - 0.10 * min(deviation, 0.5)  # Penalize deviation up to 5%
    
    # Component 3: Stagnation response (if stuck, reduce alpha to emphasize reduction)
    if stagnation_counter > max_stagnation / 2:
        alpha_stagnation = 0.92  # Lower alpha → more feature reduction pressure
    else:
        alpha_stagnation = 0.99
    
    # Weighted combination: time (50%), feature (30%), stagnation (20%)
    alpha = 0.50 * alpha_time + 0.30 * alpha_feature + 0.20 * alpha_stagnation
    alpha = np.clip(alpha, 0.85, 0.99)  # Constrain to [0.85, 0.99]
    beta = 1.0 - alpha
    
    return alpha, beta


# ---------- data loading ----------
def load_dataset_from_csv(filepath: str = 'dataset.csv'):
    try:
        df = pd.read_csv(filepath)
        if df.shape[1] < 2:
            raise ValueError(f"Dataset must have at least 2 columns (features + target). "
                             f"Found only {df.shape[1]} columns.")
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        feature_names = list(df.columns[:-1])
        if pd.isnull(df).any().any():
            df_clean = df.dropna()
            X = df_clean.iloc[:, :-1].values
            y = df_clean.iloc[:, -1].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        if y.dtype == 'object' or len(np.unique(y)) <= 20:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = le.fit_transform(y)
        return X_scaled, y, feature_names
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file '{filepath}' not found.")
    except Exception as e:
        raise Exception(f"Error loading dataset: {str(e)}")


# ---------- runner with ADAPTIVE ALPHA ----------
def test_binary_qhipfa_dynamic_csv():
    print("Binary QHIPFA Feature Selection - Adaptive Alpha")
    print("=" * 60)
    try:
        X_scaled, y, feature_names = load_dataset_from_csv('dataset.csv')
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
        )

        # Create BinaryQHIPFA instance first to access its state
        binary_qhipfa = BinaryQHIPFA(
            population_size=20,
            max_iterations=50,
            dimensions=X_train.shape[1],
            random_seed=42
        )

        def feature_selection_fitness(binary_solution):
            try:
                selected_indices = np.where(binary_solution == 1)[0]
                if len(selected_indices) == 0:
                    return 1.0
                X_selected = X_train[:, selected_indices]
                if X_selected.shape[1] > 20:
                    return 0.8 + 0.2 * (len(selected_indices) / len(binary_solution))
                
                classifier = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
                cv_scores = cross_val_score(classifier, X_selected, y_train, cv=2, scoring='accuracy')
                accuracy = np.mean(cv_scores)
                
                # NEW: ADAPTIVE ALPHA (Hybrid Strategy)
                alpha, beta = adaptive_alpha_hybrid(
                    binary_qhipfa.current_iteration,
                    binary_qhipfa.max_iter,
                    len(selected_indices),
                    len(binary_solution),
                    binary_qhipfa.stagnation_counter,
                    binary_qhipfa.max_stagnation
                )
                
                feature_ratio = len(selected_indices) / len(binary_solution)
                fitness = alpha * (1 - accuracy) + beta * feature_ratio
                return fitness
            except Exception as e:
                return 1.0

        # reset log and write header
        with open("BQIHPFA_LOG.csv", "w") as f:
            f.write("seed,algo,dataset,iter,eval,best,fitness,sel,dim,ts_ms\n")

        # Track memory
        process = psutil.Process()
        mem_before = process.memory_info().rss / (1024 * 1024)  # MB

        start_time = time.time()
        binary_qhipfa.set_run_context(seed=42, algo="BQIHPFA-AdaptiveAlpha", dataset="dataset", start_time=start_time)

        best_features, best_fitness = binary_qhipfa.optimize(
            feature_selection_fitness, verbose=True
        )
        end_time = time.time()

        # Track peak memory after optimization
        mem_after = process.memory_info().rss / (1024 * 1024)  # MB
        peak_memory_mb = max(mem_before, mem_after)

        selected_indices = np.where(best_features == 1)[0]
        selected_feature_names = [feature_names[i] for i in selected_indices]

        if len(selected_indices) > 0:
            classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            classifier.fit(X_train[:, selected_indices], y_train)
            train_accuracy = classifier.score(X_train[:, selected_indices], y_train)
            test_accuracy = classifier.score(X_test[:, selected_indices], y_test)
        else:
            train_accuracy = 0.0
            test_accuracy = 0.0

        print("\n" + "=" * 60)
        print("OPTIMIZATION RESULTS (ADAPTIVE ALPHA)")
        print("=" * 60)
        print(f"Optimization time: {end_time - start_time:.2f} seconds")
        print(f"Peak memory usage: {peak_memory_mb:.2f} MB")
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
        print("\nCreating a sample dataset for demonstration...")
        create_sample_dataset()
        return None, None, None, None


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
    feature_names = [f'feature_{i+1}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    df.to_csv('dataset.csv', index=False)
    print("Sample dataset 'dataset.csv' created successfully!")


if __name__ == "__main__":
    result = test_binary_qhipfa_dynamic_csv()
    if result[0] is not None:
        binary_qhipfa, best_features, selected_indices, selected_feature_names = result
        print(f"\nOptimization completed successfully with ADAPTIVE ALPHA!")
    else:
        print(f"\nOptimization failed. Please check the dataset and try again.")
