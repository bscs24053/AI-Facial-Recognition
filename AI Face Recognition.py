import os
import random
import numpy as np
from PIL import Image

def load_image(path):
    try:
        img = Image.open(path).convert('L')
        return np.array(img, dtype=np.float64).flatten()
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None

def standardize(X):
    mu = np.mean(X, axis=1, keepdims=True)
    sigma = np.std(X, axis=1, keepdims=True) + 1e-8
    return (X - mu) / sigma, mu, sigma

def pca(X, variance_ratio=0.99):
    D, N = X.shape

    C = (X.T @ X) / (N - 1)
    eigvals, eigvecs_small = np.linalg.eigh(C)

    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs_small = eigvecs_small[:, order]

    valid = eigvals > 1e-10
    eigvals = eigvals[valid]
    eigvecs_small = eigvecs_small[:, valid]

    if len(eigvals) == 0:
        return np.zeros((D, 1)), np.array([1.0])

    eigvecs = X @ eigvecs_small
    eigvecs /= np.linalg.norm(eigvecs, axis=0, keepdims=True) + 1e-10

    cumulative = np.cumsum(eigvals) / np.sum(eigvals)
    k = np.searchsorted(cumulative, variance_ratio) + 1
    k = min(k, len(eigvals))

    return eigvecs[:, :k], eigvals[:k]

def reconstruct(x, mean, std, basis):
    x_std = (x.reshape(-1, 1) - mean) / std
    coeffs = basis.T @ x_std
    x_hat = basis @ coeffs
    return x_hat * std + mean


def reconstruction_error(x, x_hat):
    return np.linalg.norm(x - x_hat.flatten())

def parse_yale_faces(root):
    if not os.path.exists(root):
        raise ValueError(f"Dataset directory not found: {root}")

    subjects = {}
    files = os.listdir(root)

    expr_map = {
        'centerlight': 'normal',
        'glasses': 'glasses',
        'noglasses': 'noglasses',
        'leftlight': 'leftlight',
        'rightlight': 'rightlight',
    }

    for fname in files:
        if not fname.startswith('subject'):
            continue
        if '(' in fname:
            continue

        name = fname.replace('.gif', '')
        parts = name.split('.')
        subject = parts[0]

        if len(parts) == 1:
            expr = 'normal'
        else:
            expr = expr_map.get(parts[1], parts[1])

        full_path = os.path.join(root, fname)
        subjects.setdefault(subject, []).append((expr, full_path))

    if not subjects:
        raise ValueError("No valid Yale face images found")

    return subjects

def train_person_pca(data, n_train=10):
    models = {}

    for subject, samples in data.items():
        if len(samples) < n_train + 1:
            continue

        random.shuffle(samples)
        train_samples = samples[:n_train]

        vectors = []
        for _, path in train_samples:
            img = load_image(path)
            if img is not None:
                vectors.append(img)

        if len(vectors) < 2:
            continue

        X = np.column_stack(vectors)
        Xs, mu, sigma = standardize(X)
        basis, eigvals = pca(Xs)

        models[subject] = {
            'basis': basis,
            'mean': mu,
            'std': sigma,
            'eigvals': eigvals,
            'n_components': basis.shape[1]
        }

    return models


def test_person_pca(data, models, n_train=10):
    correct = 0
    total = 0

    print("PERSON IDENTIFICATION RESULTS")

    for subject, samples in data.items():
        if subject not in models or len(samples) < n_train + 1:
            continue

        test_path = samples[-1][1]
        x = load_image(test_path)
        if x is None:
            continue

        errors = {}
        for s, model in models.items():
            x_hat = reconstruct(x, model['mean'], model['std'], model['basis'])
            errors[s] = reconstruction_error(x, x_hat)

        predicted = min(errors, key=errors.get)
        is_correct = predicted == subject

        correct += is_correct
        total += 1

        mark = "✓" if is_correct else "✗"
        print(f"{mark} True: {subject}, Predicted: {predicted}, Error: {errors[predicted]:.2f}")

    acc = (correct / total * 100) if total else 0
    print(f"Accuracy: {correct}/{total} ({acc:.2f}%)")
    return acc

def organize_by_expression(data, expressions):
    grouped = {e: [] for e in expressions}
    for _, samples in data.items():
        for expr, path in samples:
            if expr in expressions:
                grouped[expr].append(path)
    return grouped

def balance_expression_data(expr_data):
    counts = [len(v) for v in expr_data.values() if len(v) > 0]
    min_count = min(counts) if counts else 1

    balanced = {}
    for expr, paths in expr_data.items():
        random.shuffle(paths)
        balanced[expr] = paths[:min_count]

    return balanced

def train_expression_pca(expr_data):
    models = {}

    for expr, paths in expr_data.items():
        if len(paths) < 2:
            continue

        imgs = []
        for p in paths:
            img = load_image(p)
            if img is not None:
                imgs.append(img)

        if len(imgs) < 2:
            continue

        X = np.column_stack(imgs)
        Xs, mu, sigma = standardize(X)
        basis, eigvals = pca(Xs, variance_ratio=0.95)

        models[expr] = {
            'basis': basis,
            'mean': mu,
            'std': sigma,
            'eigvals': eigvals,
            'n_components': basis.shape[1]
        }

    return models


def test_expression_pca(test_images, models):
    correct = 0
    total = 0

    confusion = {e: {p: 0 for p in models} for e in models}

    print("\nEXPRESSION RECOGNITION RESULTS")

    for true_expr, path in test_images:
        if true_expr not in models:
            continue

        x = load_image(path)
        if x is None:
            continue

        errors = {}
        for expr, model in models.items():
            x_hat = reconstruct(x, model['mean'], model['std'], model['basis'])
            errors[expr] = reconstruction_error(x, x_hat)

        predicted = min(errors, key=errors.get)
        correct += predicted == true_expr
        total += 1
        confusion[true_expr][predicted] += 1

        mark = "✓" if predicted == true_expr else "✗"
        print(f"{mark} True: {true_expr:10s}, Predicted: {predicted:10s}, Error: {errors[predicted]:.2f}")

    acc = (correct / total * 100) if total else 0
    print(f"Accuracy: {correct}/{total} ({acc:.2f}%)")

    print("\nConfusion Matrix:")
    print(f"{'True\\Pred':<12}", end='')
    for e in sorted(models):
        print(f"{e[:8]:>8}", end='')
    print()

    for t in sorted(models):
        print(f"{t:<12}", end='')
        for p in sorted(models):
            print(f"{confusion[t][p]:8d}", end='')
        print()

    print("\nPer-Class Accuracy:")
    for e in sorted(models):
        total_e = sum(confusion[e].values())
        if total_e > 0:
            acc_e = confusion[e][e] / total_e * 100
            print(f"  {e:12s}: {confusion[e][e]:2d}/{total_e:2d} ({acc_e:5.1f}%)")

    return acc


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    ROOT = "./yalefaces"
    EXPRESSIONS = ['happy', 'normal', 'sad', 'sleepy', 'surprised', 'wink']

    print("PCA-BASED FACE RECOGNITION SYSTEM")
    print("Loading Yale Faces Dataset...")

    data = parse_yale_faces(ROOT)

    print(f"✓ Loaded {len(data)} subjects")
    print(f"✓ Total images: {sum(len(v) for v in data.values())}")

    print("\nPART 1: PERSON IDENTIFICATION")
    person_models = train_person_pca(data, n_train=10)
    test_person_pca(data, person_models, n_train=10)

    print("\nPART 2: EXPRESSION RECOGNITION")
    subjects = list(data.keys())
    random.shuffle(subjects)

    train_subjects = subjects[:10]
    test_subjects = subjects[10:]

    train_data = {s: data[s] for s in train_subjects}
    expr_train = balance_expression_data(organize_by_expression(train_data, EXPRESSIONS))
    expr_models = train_expression_pca(expr_train)

    test_images = [(expr, path) for s in test_subjects for expr, path in data[s] if expr in EXPRESSIONS]
    test_expression_pca(test_images, expr_models)
