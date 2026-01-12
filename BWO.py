import numpy as np
import pandas as pd
import random
import time
import psutil
from typing import Callable, Tuple, List
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder


class BinaryWOA:
    def __init__(self,
                 population_size: int = 20,
                 max_iterations: int = 50,
                 dimensions: int = 10,
                 random_seed: int = None,
                 transfer: str = "S",   # "S" or "V"
                 b_spiral: float = 1.0):
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)
        self.seed = random_seed
        self.N = population_size
        self.max_iter = max_iterations
        self.dim = dimensions
        self.transfer = transfer
        self.b_spiral = b_spiral
        self.population = None
        self.fitness = None
        self.best_history = []
        self.evaluations = 0
        self.best_idx = None
        # run-context fields (set via set_run_context)
        self._ctx_seed = -1
        self._ctx_algo = "BWO"
        self._ctx_dataset = "DATA"
        self._ctx_start_time = None
        self._ctx_iter = 0

    # -------- run context --------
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

    # ---------- transfer functions ----------
    def _sigmoid(self, x):
        x = np.clip(x, -10, 10)
        return 1.0 / (1.0 + np.exp(-x))

    def _vshape(self, x):
        x = np.clip(x, -10, 10)
        return np.abs((2/np.pi) * np.arctan((np.pi/2) * x))

    # Stabilized, annealed flip: only flip if strong probability AND random < prob
    def _to_binary(self, val, curr_bit, q_anneal=1.0, p_thresh=0.5):
        if self.transfer.upper() == "S":
            p_base = self._sigmoid(val)
        else:
            p_base = self._vshape(val)
        p = p_base * q_anneal
        if p > p_thresh and np.random.rand() < p:
            return 1 - curr_bit
        return curr_bit

    def _repair(self, vec):
        if np.sum(vec) == 0:
            vec[np.random.randint(0, self.dim)] = 1
        return vec

    # ---------- helpers ----------
    def _changed_indices(self, old_pop: np.ndarray, new_pop: np.ndarray) -> List[int]:
        diffs = np.any(old_pop != new_pop, axis=1)
        return np.where(diffs)[0].tolist()

    # ---------- logging (rich CSV row per evaluation) ----------
    def _log_eval_row(self, fitness_value: float, best_so_far: float, row_bits: np.ndarray):
        try:
            sel_count = int(np.sum(row_bits)) if row_bits is not None else -1
            with open("BWO_LOG.csv", "a") as f:
                f.write("{seed},{algo},{ds},{it},{ev},{best:.8f},{fit:.8f},{sel},{dim},{ts}\n".format(
                    seed=self._ctx_seed,
                    algo=self._ctx_algo,
                    ds=self._ctx_dataset,
                    it=self._ctx_iter,
                    ev=self.evaluations,
                    best=best_so_far,
                    fit=fitness_value,
                    sel=sel_count,
                    dim=self.dim,
                    ts=self._now_ms()
                ))
        except Exception:
            pass

    # ---------- core ----------
    def initialize(self):
        self.population = np.random.randint(0, 2, (self.N, self.dim))
        for i in range(self.N):
            if np.sum(self.population[i]) == 0:
                self.population[i, np.random.randint(0, self.dim)] = 1
        self.fitness = np.full(self.N, np.inf)

    def evaluate(self, objective: Callable, idxs=None):
        if idxs is None:
            idxs = range(self.N)
        for i in idxs:
            f = objective(self.population[i])
            self.fitness[i] = f
            self.evaluations += 1
            best_so_far = float(np.min(self.fitness))
            self._log_eval_row(f, best_so_far, self.population[i])
        self.best_idx = int(np.argmin(self.fitness))
        self.best_history.append(self.fitness[self.best_idx])

    def optimize(self, objective: Callable, verbose=True) -> Tuple[np.ndarray, float]:
        if self.seed is not None:
            np.random.seed(self.seed)
            random.seed(self.seed)

        self.initialize()
        self._ctx_iter = 0
        # full evaluation once
        self.evaluate(objective)

        for t in range(self.max_iter):
            self._ctx_iter = t + 1  # tag subsequent evaluate logs with the current iteration

            # early convergence check with evals printout
            if len(self.best_history) > 5 and np.std(self.best_history[-5:]) < 1e-6:
                if verbose:
                    print(f"[BWO] Converged early at iteration {t}, evaluations={self.evaluations}")
                break

            a = 2 - 2 * (t / max(self.max_iter - 1, 1))  # linearly decreasing
            A = 2 * a * np.random.rand(self.N, self.dim) - a
            C = 2 * np.random.rand(self.N, self.dim)
            p_sel = np.random.rand(self.N, self.dim)                 # encircle/explore vs spiral
            l = np.random.uniform(-1, 1, size=(self.N, self.dim))    # spiral parameter

            leader = self.population[self.best_idx].astype(float)
            X = self.population.astype(float)

            # Distances
            D_leader = np.abs(C * leader - X)

            # Encircling (|A|<1) and exploration (|A|>=1)
            X_encircle = leader - A * D_leader
            rand_idx = np.random.randint(0, self.N, size=self.N)
            X_rand = self.population[rand_idx].astype(float)
            D_rand = np.abs(C * X_rand - X)
            X_explore = X_rand - A * D_rand

            # Spiral motion
            X_spiral = (D_leader * np.exp(self.b_spiral * l) * np.cos(2 * np.pi * l)) + leader

            # Choose per-dimension action
            X_new_cont = np.where(p_sel < 0.5,
                                  np.where(np.abs(A) < 1, X_encircle, X_explore),
                                  X_spiral)

            # Anneal flips and raise threshold over time to stabilize
            q = max(0.1, 1.0 - (t / self.max_iter))          # 1.0 -> 0.1
            p_thresh = 0.5 + 0.3 * (t / self.max_iter)       # 0.5 -> 0.8

            old_pop = self.population.copy()
            candidate = old_pop.copy()

            # Build candidate without committing
            for i in range(self.N):
                for d in range(self.dim):
                    candidate[i, d] = self._to_binary(X_new_cont[i, d],
                                                      candidate[i, d],
                                                      q_anneal=q,
                                                      p_thresh=p_thresh)
                candidate[i] = self._repair(candidate[i])

            # Detect changed whales before committing
            changed_all = self._changed_indices(old_pop, candidate)

            # Optional filter: minimal Hamming change and evaluation gate
            h_min = 1
            r_eval = max(0.3, 1.0 - (t / self.max_iter))     # 1.0 -> 0.3
            changed = []
            for i in changed_all:
                h = np.count_nonzero(old_pop[i] != candidate[i])
                if h >= h_min and np.random.rand() < r_eval:
                    changed.append(i)

            if changed:
                # Stage changed rows for evaluation
                tmp = old_pop.copy()
                tmp[changed] = candidate[changed]
                self.population = tmp
                self.evaluate(objective, idxs=changed)
                # Finalize population to candidate
                self.population = candidate
            else:
                # no evaluated changes; keep history length aligned
                self.best_history.append(self.fitness[self.best_idx])
                self.population = old_pop

            if verbose and (t % 10 == 0 or t == self.max_iter - 1):
                print(f"[BWO] Iter {t:3d}: best_f={self.fitness[self.best_idx]:.6f}, "
                      f"sel={np.sum(self.population[self.best_idx])}/{self.dim}, "
                      f"evals={self.evaluations}")

        best = self.population[self.best_idx].copy()
        best_f = self.fitness[self.best_idx]
        return best, best_f


# ---------- dataset, fitness, runner ----------
def load_dataset_from_csv(filepath='dataset.csv'):
    df = pd.read_csv(filepath)
    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least 2 columns (features + target).")
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    if pd.isnull(df).any().any():
        df = df.dropna()
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    if y.dtype == 'object' or len(np.unique(y)) <= 20:
        le = LabelEncoder()
        y = le.fit_transform(y)
    return X, y, list(df.columns[:-1])


def bwo_fitness_factory(X_train, y_train, alpha=0.99, beta=0.01):
    def fitness(bits):
        idx = np.where(bits == 1)[0]
        if len(idx) == 0:
            return 1.0
        Xs = X_train[:, idx]
        # keep your heuristic branch for fairness with BQIHPFA
        if Xs.shape[1] > 20:
            return 0.8 + 0.2 * (len(idx) / len(bits))
        clf = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=1)
        scores = cross_val_score(clf, Xs, y_train, cv=2, scoring='accuracy')
        acc = np.mean(scores)
        fr = len(idx) / len(bits)
        return alpha * (1 - acc) + beta * fr
    return fitness


def create_sample_dataset(path='dataset.csv'):
    from sklearn.datasets import make_classification
    X, y = make_classification(
        n_samples=200,
        n_features=15,
        n_informative=8,
        n_redundant=3,
        n_clusters_per_class=1,
        random_state=42
    )
    cols = [f'feature_{i+1}' for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df['target'] = y
    df.to_csv(path, index=False)
    print(f"Sample dataset written to {path} with shape {df.shape}")


def run_bwo_on_csv(seed=42, transfer="S", b_spiral=1.0, dataset_name="dataset"):
    # reset log for clean convergence file and write header
    with open("BWO_LOG.csv", "w") as f:
        f.write("seed,algo,dataset,iter,eval,best,fitness,sel,dim,ts_ms\n")

    np.random.seed(seed)
    random.seed(seed)

    print("Binary WOA Feature Selection - Dynamic CSV Dataset")
    print("=" * 60)
    try:
        X, y, feature_names = load_dataset_from_csv('dataset.csv')
        print(f"Loaded dataset.csv: X={X.shape}, classes={np.unique(y)}")
    except Exception as e:
        print(f"Dataset load failed: {e}")
        print("Creating a sample dataset...")
        create_sample_dataset('dataset.csv')
        X, y, feature_names = load_dataset_from_csv('dataset.csv')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    fitness = bwo_fitness_factory(X_train, y_train, alpha=0.99, beta=0.01)
    bwo = BinaryWOA(population_size=20,
                    max_iterations=50,
                    dimensions=X_train.shape[1],
                    random_seed=seed,
                    transfer=transfer,
                    b_spiral=b_spiral)

    # Track memory
    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)  # MB

    start = time.time()
    bwo.set_run_context(seed=seed, algo="BWO", dataset=dataset_name, start_time=start)
    best_bits, best_fit = bwo.optimize(fitness, verbose=True)
    end = time.time()

    # Track peak memory after optimization
    mem_after = process.memory_info().rss / (1024 * 1024)  # MB
    peak_memory_mb = max(mem_before, mem_after)

    sel_idx = np.where(best_bits == 1)[0]
    if len(sel_idx) > 0:
        clf = RandomForestClassifier(n_estimators=100, random_state=seed)
        clf.fit(X_train[:, sel_idx], y_train)
        train_acc = clf.score(X_train[:, sel_idx], y_train)
        test_acc = clf.score(X_test[:, sel_idx], y_test)
    else:
        train_acc = 0.0
        test_acc = 0.0

    print("\n" + "=" * 60)
    print("BWO RESULTS")
    print("=" * 60)
    print(f"Optimization time: {end - start:.2f} s")
    print(f"Peak memory usage: {peak_memory_mb:.2f} MB")
    print(f"Best fitness: {best_fit:.6f}")
    print(f"Selected features: {len(sel_idx)}/{X_train.shape[1]}")
    print(f"Feature reduction: {(1 - len(sel_idx)/X_train.shape[1]) * 100:.1f}%")
    print(f"Training accuracy: {train_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Total evaluations: {bwo.evaluations}")
    print(f"Selected indices: {sel_idx.tolist()}")
    return bwo, best_bits, sel_idx


if __name__ == "__main__":
    bwo, best_bits, sel_idx = run_bwo_on_csv(seed=42, transfer="S", b_spiral=1.0, dataset_name="dataset")
    print("\nBWO completed.")
