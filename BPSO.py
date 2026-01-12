import numpy as np
import pandas as pd
import random
import math
import signal
import sys
import time
import psutil
from sklearn.model_selection import cross_val_score
from typing import Tuple, Callable


class BinaryPSO:
    def __init__(self,
                 population_size: int = 30,
                 max_iterations: int = 100,
                 dimensions: int = 10,
                 w_max: float = 0.9,
                 w_min: float = 0.4,
                 c1_init: float = 2.5,
                 c1_final: float = 0.5,
                 c2_init: float = 0.5,
                 c2_final: float = 2.5,
                 random_seed: int = None,
                 eval_budget: int = 1020,
                 max_stagnation: int = 20,
                 min_improvement: float = 1e-8):
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)

        self.N = population_size
        self.max_iter = max_iterations
        self.dim = dimensions

        self.population = None
        self.velocity = None
        self.pbest = None
        self.pbest_fitness = None
        self.gbest = None
        self.gbest_fitness = float('inf')

        self.w_max = w_max
        self.w_min = w_min
        self.c1_init = c1_init
        self.c1_final = c1_final
        self.c2_init = c2_init
        self.c2_final = c2_final

        self.function_evaluations = 0
        self.eval_budget = eval_budget
        self.max_stagnation = max_stagnation
        self.min_improvement = min_improvement
        self.stagnation_counter = 0

        # Run-context for rich logging
        self._ctx_seed = -1
        self._ctx_algo = "BPSO"
        self._ctx_dataset = "DATA"
        self._ctx_start_time = None
        self._ctx_iter = 0

    # ---------- run context ----------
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

    # ---------- logging ----------
    def _log_eval_row(self, eval_fitness_val: float, best_so_far_fitness: float, row_bits: np.ndarray):
        sel_count = int(np.sum(row_bits)) if row_bits is not None else -1
        with open("BPSO_LOG.csv", "a") as f:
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

    # ---------- core ----------
    def initialize_population(self):
        self.population = np.random.randint(0, 2, (self.N, self.dim))
        self.velocity = np.random.uniform(-1, 1, (self.N, self.dim))
        self.pbest = self.population.copy()
        self.pbest_fitness = np.full(self.N, float('inf'))
        self.gbest = np.zeros(self.dim, dtype=int)
        self.gbest_fitness = float('inf')

        for i in range(self.N):
            if np.sum(self.population[i]) == 0:
                self.population[i][np.random.randint(0, self.dim)] = 1

    def sigmoid_transfer_function(self, v: np.ndarray) -> np.ndarray:
        v_clipped = np.clip(v, -10, 10)
        return 1.0 / (1.0 + np.exp(-v_clipped))

    def update_velocity(self, iteration: int):
        w = self.w_max - (self.w_max - self.w_min) * iteration / self.max_iter
        c1 = self.c1_init - (self.c1_init - self.c1_final) * iteration / self.max_iter
        c2 = self.c2_init + (self.c2_final - self.c2_init) * iteration / self.max_iter

        for i in range(self.N):
            r1 = np.random.random(self.dim)
            r2 = np.random.random(self.dim)
            cognitive_component = c1 * r1 * (self.pbest[i] - self.population[i])
            social_component = c2 * r2 * (self.gbest - self.population[i])
            self.velocity[i] = w * self.velocity[i] + cognitive_component + social_component

    def update_position(self):
        for i in range(self.N):
            probabilities = self.sigmoid_transfer_function(self.velocity[i])
            for d in range(self.dim):
                if np.random.random() < probabilities[d]:
                    self.population[i, d] = 1 - self.population[i, d]
            if np.sum(self.population[i]) == 0:
                self.population[i][np.random.randint(0, self.dim)] = 1

    def evaluate_population(self, objective_function: Callable):
        for i in range(self.N):
            if self.function_evaluations >= self.eval_budget:
                break
            try:
                fit_val = objective_function(self.population[i])
                self.function_evaluations += 1

                # Log the current evaluation with rich schema
                self._log_eval_row(fit_val, self.gbest_fitness, self.population[i])

                if fit_val < self.pbest_fitness[i]:
                    self.pbest_fitness[i] = fit_val
                    self.pbest[i] = self.population[i].copy()

                if fit_val < self.gbest_fitness:
                    improvement = self.gbest_fitness - fit_val
                    if improvement > self.min_improvement:
                        self.stagnation_counter = 0
                    else:
                        self.stagnation_counter += 1
                    self.gbest_fitness = fit_val
                    self.gbest = self.population[i].copy()
                else:
                    self.stagnation_counter += 1
            except Exception as e:
                self.pbest_fitness[i] = max(self.pbest_fitness[i], 1.0)
                # Log the fallback fitness and the best-so-far at moment of failure
                self._log_eval_row(self.pbest_fitness[i], self.gbest_fitness, self.population[i])
                if self.pbest_fitness[i] < self.gbest_fitness:
                    self.gbest_fitness = self.pbest_fitness[i]
                    self.gbest = self.pbest[i].copy()

    def check_convergence(self):
        return (self.function_evaluations >= self.eval_budget or
                self.stagnation_counter >= self.max_stagnation)

    def optimize(self, objective_function: Callable, verbose: bool = True) -> Tuple[np.ndarray, float]:
        def signal_handler(sig, frame):
            print(f"\nOptimization interrupted at iteration {iteration}")
            print(f"Best fitness so far: {self.gbest_fitness:.6f}")
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        try:
            self.initialize_population()
            self._ctx_iter = 0
            self.evaluate_population(objective_function)

            for iteration in range(self.max_iter):
                self._ctx_iter = iteration + 1  # tag logs with current iteration index

                if self.check_convergence():
                    if verbose:
                        print(f"Converged early at iteration {iteration}. "
                              f"Function evaluations: {self.function_evaluations}, "
                              f"Stagnation count: {self.stagnation_counter}")
                    break

                self.update_velocity(iteration)
                self.update_position()
                self.evaluate_population(objective_function)

                if verbose and iteration % 10 == 0:
                    num_selected = int(np.sum(self.gbest))
                    print(f"Iteration {iteration}: Best fitness = {self.gbest_fitness:.6f}, "
                          f"Selected features = {num_selected}/{self.dim}, "
                          f"Evaluations = {self.function_evaluations}")

        except KeyboardInterrupt:
            print(f"\nOptimization interrupted by user at iteration {iteration}")
        except Exception as e:
            print(f"Error during optimization: {e}")

        return self.gbest, self.gbest_fitness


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

        from sklearn.preprocessing import StandardScaler, LabelEncoder
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        if y.dtype == 'object' or len(np.unique(y)) <= 20:
            le = LabelEncoder()
            y = le.fit_transform(y)

        return X_scaled, y, feature_names

    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file '{filepath}' not found.")
    except Exception as e:
        raise Exception(f"Error loading dataset: {str(e)}")


# ---------- runner ----------
def test_binary_pso_dynamic_csv():
    print("Binary PSO Feature Selection - Dynamic CSV Dataset")
    print("=" * 60)

    try:
        X_scaled, y, feature_names = load_dataset_from_csv('dataset.csv')
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y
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

                alpha = 0.99
                beta = 0.01
                feature_ratio = len(selected_indices) / len(binary_solution)
                fitness = alpha * (1 - accuracy) + beta * feature_ratio
                return fitness
            except Exception as e:
                return 1.0

        binary_pso = BinaryPSO(
            population_size=20,
            max_iterations=50,
            dimensions=X_train.shape[1],
            random_seed=42,
            eval_budget=1020,
            max_stagnation=20,
            min_improvement=1e-8
        )

        # reset log and write header
        with open("BPSO_LOG.csv", "w") as f:
            f.write("seed,algo,dataset,iter,eval,best,fitness,sel,dim,ts_ms\n")

        # Track memory
        process = psutil.Process()
        mem_before = process.memory_info().rss / (1024 * 1024)  # MB

        start_time = time.time()
        # set run context for logging (algo and dataset tags can be customized)
        binary_pso.set_run_context(seed=42, algo="BPSO", dataset="dataset", start_time=start_time)

        best_features, best_fitness = binary_pso.optimize(feature_selection_fitness, verbose=True)

        end_time = time.time()

        # Track peak memory after optimization
        mem_after = process.memory_info().rss / (1024 * 1024)  # MB
        peak_memory_mb = max(mem_before, mem_after)

        selected_indices = np.where(best_features == 1)[0]

        if len(selected_indices) > 0:
            final_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            final_classifier.fit(X_train[:, selected_indices], y_train)
            train_accuracy = final_classifier.score(X_train[:, selected_indices], y_train)
            test_accuracy = final_classifier.score(X_test[:, selected_indices], y_test)
        else:
            train_accuracy = 0.0
            test_accuracy = 0.0

        print("\n" + "=" * 60)
        print("OPTIMIZATION RESULTS")
        print("=" * 60)
        print(f"Optimization time: {end_time - start_time:.2f} seconds")
        print(f"Peak memory usage: {peak_memory_mb:.2f} MB")
        print(f"Best fitness: {best_fitness:.6f}")
        print(f"Selected features: {len(selected_indices)}/{X_train.shape[1]}")
        print(f"Feature reduction: {(1 - len(selected_indices)/X_train.shape[1])*100:.1f}%")
        print(f"Training accuracy: {train_accuracy:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Total function evaluations: {binary_pso.function_evaluations}")
        print(f"Selected Feature Indices: {selected_indices.tolist()}")

        return binary_pso, best_features, selected_indices

    except Exception as e:
        print(f"Error: {e}")
        print("\nCreating a sample dataset for demonstration...")
        create_sample_dataset()
        return None, None, None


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
    print("Sample dataset 'dataset.csv' created.")


if __name__ == "__main__":
    result = test_binary_pso_dynamic_csv()
    if result[0] is not None:
        print("\nBinary PSO optimization completed successfully!")
    else:
        print("\nOptimization failed or dataset missing. See tips above.")
