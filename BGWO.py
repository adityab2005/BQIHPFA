import numpy as np
import pandas as pd
import random
import time
import psutil
from typing import Callable, Tuple, List
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder


class BinaryGWO:
    def __init__(self,
                 population_size: int = 20,
                 max_iterations: int = 50,
                 dimensions: int = 10,
                 random_seed: int = None,
                 transfer: str = "S"):  # "S" or "V"
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)
        self.seed = random_seed
        self.N = population_size
        self.max_iter = max_iterations
        self.dim = dimensions
        self.transfer = transfer
        self.population = None
        self.fitness = None
        self.best_history = []
        self.evaluations = 0
        self.alpha_idx = None
        self.beta_idx = None
        self.delta_idx = None
        # run-context logging
        self._ctx_seed = -1
        self._ctx_algo = "BGWO"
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

    # ---------- logging: rich CSV row per evaluation ----------
    def _log_eval_row(self, fitness_value: float, best_so_far: float, row_bits: np.ndarray):
        try:
            sel_count = int(np.sum(row_bits)) if row_bits is not None else -1
            with open("BGWO_LOG.csv", "a") as f:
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

    # ---------- core steps ----------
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

        order = np.argsort(self.fitness)
        self.alpha_idx, self.beta_idx, self.delta_idx = order[0], order[1], order[2]
        self.best_history.append(self.fitness[self.alpha_idx])

    def optimize(self, objective: Callable, verbose=True) -> Tuple[np.ndarray, float]:
        # deterministic run
        if self.seed is not None:
            np.random.seed(self.seed)
            random.seed(self.seed)

        self.initialize()
        self._ctx_iter = 0
        # initial full evaluation
        self.evaluate(objective)

        for t in range(self.max_iter):
            self._ctx_iter = t + 1  # tag evaluate logs with the current iteration

            # early stop on stagnation
            if len(self.best_history) > 5 and np.std(self.best_history[-5:]) < 1e-6:
                if verbose:
                    print(f"[BGWO] Converged early at iteration {t}, evaluations={self.evaluations}")
                break

            # standard GWO coefficients
            a = 2 - 2 * (t / max(self.max_iter - 1, 1))
            alpha = self.population[self.alpha_idx]
            beta  = self.population[self.beta_idx]
            delta = self.population[self.delta_idx]

            A_alpha = 2 * np.random.rand(self.N, self.dim) * a - a
            C_alpha = 2 * np.random.rand(self.N, self.dim)
            A_beta  = 2 * np.random.rand(self.N, self.dim) * a - a
            C_beta  = 2 * np.random.rand(self.N, self.dim)
            A_delta = 2 * np.random.rand(self.N, self.dim) * a - a
            C_delta = 2 * np.random.rand(self.N, self.dim)

            X = self.population.astype(float)
            D_alpha = np.abs(C_alpha * alpha - X)
            D_beta  = np.abs(C_beta  * beta  - X)
            D_delta = np.abs(C_delta * delta - X)

            X1 = alpha - A_alpha * D_alpha
            X2 = beta  - A_beta  * D_beta
            X3 = delta - A_delta * D_delta
            Xnew_cont = (X1 + X2 + X3) / 3.0

            # Anneal flips over time; raise threshold over time for stronger stability
            q = max(0.1, 1.0 - (t / self.max_iter))            # 1.0 -> 0.1
            p_thresh = 0.5 + 0.3 * (t / self.max_iter)         # 0.5 -> 0.8

            old_pop = self.population.copy()
            candidate = old_pop.copy()

            # build candidate without committing
            for i in range(self.N):
                for d in range(self.dim):
                    candidate[i, d] = self._to_binary(Xnew_cont[i, d],
                                                      candidate[i, d],
                                                      q_anneal=q,
                                                      p_thresh=p_thresh)
                candidate[i] = self._repair(candidate[i])

            # detect changed wolves before committing
            changed_all = self._changed_indices(old_pop, candidate)

            # Optional extra filter: minimal Hamming change and evaluation gate
            h_min = 1
            r_eval = max(0.3, 1.0 - (t / self.max_iter))       # 1.0 -> 0.3
            changed = []
            for i in changed_all:
                h = np.count_nonzero(old_pop[i] != candidate[i])
                if h >= h_min and np.random.rand() < r_eval:
                    changed.append(i)

            if changed:
                # Stage only changed rows for evaluation
                tmp = old_pop.copy()
                tmp[changed] = candidate[changed]
                self.population = tmp
                self.evaluate(objective, idxs=changed)
                # finalize full candidate after evaluation
                self.population = candidate
            else:
                # no evaluated changes this iteration; keep history in sync
                self.best_history.append(self.fitness[self.alpha_idx])
                self.population = old_pop

            if verbose and (t % 10 == 0 or t == self.max_iter - 1):
                print(f"[BGWO] Iter {t:3d}: best_f={self.fitness[self.alpha_idx]:.6f}, "
                      f"sel={np.sum(self.population[self.alpha_idx])}/{self.dim}, "
                      f"evals={self.evaluations}")

        best = self.population[self.alpha_idx].copy()
        best_f = self.fitness[self.alpha_idx]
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


def bgwo_fitness_factory(X_train, y_train, alpha=0.99, beta=0.01):
    def fitness(bits):
        idx = np.where(bits == 1)[0]
        if len(idx) == 0:
            return 1.0
        Xs = X_train[:, idx]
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


def run_bgwo_on_csv(seed=42, transfer="S", dataset_name="dataset"):
    # reset log per run and write header
    with open("BGWO_LOG.csv", "w") as f:
        f.write("seed,algo,dataset,iter,eval,best,fitness,sel,dim,ts_ms\n")

    # seeds before split for reproducibility
    np.random.seed(seed)
    random.seed(seed)

    print("Binary GWO Feature Selection - Dynamic CSV Dataset")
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
    fitness = bgwo_fitness_factory(X_train, y_train, alpha=0.99, beta=0.01)
    gwo = BinaryGWO(population_size=20,
                    max_iterations=50,
                    dimensions=X_train.shape[1],
                    random_seed=seed,
                    transfer=transfer)

    # Track memory
    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)  # MB

    start = time.time()
    gwo.set_run_context(seed=seed, algo="BGWO", dataset=dataset_name, start_time=start)
    best_bits, best_fit = gwo.optimize(fitness, verbose=True)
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
    print("BGWO RESULTS")
    print("=" * 60)
    print(f"Optimization time: {end - start:.2f} s")
    print(f"Peak memory usage: {peak_memory_mb:.2f} MB")
    print(f"Best fitness: {best_fit:.6f}")
    print(f"Selected features: {len(sel_idx)}/{X_train.shape[1]}")
    print(f"Feature reduction: {(1 - len(sel_idx)/X_train.shape[1]) * 100:.1f}%")
    print(f"Training accuracy: {train_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Total evaluations: {gwo.evaluations}")
    print(f"Selected indices: {sel_idx.tolist()}")
    return gwo, best_bits, sel_idx


if __name__ == "__main__":
    gwo, best_bits, sel_idx = run_bgwo_on_csv(seed=42, transfer="S", dataset_name="dataset")
    print("\nBGWO completed.")
