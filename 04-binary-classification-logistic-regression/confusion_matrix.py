import math

yTrue = [1, 0, 1, 1, 0, 0]
yPred = [1, 0, 0, 1, 1, 0]


# écris une fonction qui renvoie { tp, tn, fp, fn }
def get_confusion_matrix(y_true: list, y_pred: list):
    tp, tn, fp, fn = 0, 0, 0, 0
    #  strict=True raises ValueError if different length
    for real, predicted in zip(y_true, y_pred, strict=True):
        # TP
        if real == 1 and predicted == 1:
            tp += 1
        # TN
        elif real == 0 and predicted == 0:
            tn += 1
        # FN
        elif real == 1 and predicted == 0:
            fn += 1
        # FP real == 0 predicted == 1
        elif real == 0 and predicted == 1:
            fp += 1
        else:
            raise ValueError(
                f"valeurs attendues 0 ou 1, reçu real={real}, predicted={predicted}"
            )
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


print(get_confusion_matrix(yTrue, yPred))

# from sklearn.metrics import confusion_matrix

# # confusion_matrix renvoie [[TN, FP], [FN, TP]]
# # .ravel() aplatit la matrice ligne par ligne
# # labels=[0, 1] garantit une matrice 2 × 2 (reel x prediction), même si une seule classe apparaît dans les données
# tn, fp, fn, tp = confusion_matrix(yTrue, yPred, labels=[0, 1]).ravel()
# print(tn, fp, fn, tp)


def compute_metrics(cm):
    """
    qui prend le dictionnaire de ta fonction get_confusion_matrix et
    renvoie accuracy, precision, recall et f1.
    Décide quoi faire en cas de division par zéro et justifie ton choix."""

    tp = cm["tp"]
    tn = cm["tn"]
    fp = cm["fp"]
    fn = cm["fn"]
    # empty matrix tp == tn == fn = fp == 0 no predictions, the model didn't do anything -> all metrics None
    if all(value == 0 for value in cm.values()):
        return {"accuracy": None, "precision": None, "recall": None, "f1": None}
    metrics = {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}

    metrics["accuracy"] = (tp + tn) / (tp + tn + fn + fp)

    try:
        metrics["precision"] = tp / (tp + fp)
    except (
        ZeroDivisionError
    ):  # no positives detected: all scores below threshold -> precision 0
        pass
    try:
        metrics["recall"] = tp / (tp + fn)
    except (
        ZeroDivisionError
    ):  # no samples from class 1 and 100% samples from class 0 -> recall 0
        pass
    try:
        metrics["f1"] = (
            2
            * metrics["precision"]
            * metrics["recall"]
            / (metrics["precision"] + metrics["recall"])
        )
    except ZeroDivisionError:  # precision and recall both 0: TP = 0 -> F1 0
        pass
    return metrics


# normal case
# assert compute_metrics(get_confusion_matrix(yTrue, yPred)) == {
#     "accuracy": 2 / 3,
#     "precision": 2 / 3,
#     "recall": 2 / 3,
#     "f1": 2 / 3,
# }

# using math.isclose to compare 2 close floats
m = compute_metrics(get_confusion_matrix(yTrue, yPred))
assert all(math.isclose(v, 2 / 3) for v in m.values())
# no alerts
assert compute_metrics(get_confusion_matrix([0, 0, 0, 0], [0, 0, 0, 0])) == {
    "accuracy": 1,
    "precision": 0,
    "recall": 0,
    "f1": 0,
}
# empty lists
m = compute_metrics(get_confusion_matrix([], []))
assert all(v is None for v in m.values())
print("✅ All tests passed!")

# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# print(accuracy_score(yTrue, yPred))
# print(
#     precision_score(yTrue, yPred, zero_division=0)
# )  # behaviour when denominator is 0, precision is 0
# print(recall_score(yTrue, yPred, zero_division=0))
# print(f1_score(yTrue, yPred, zero_division=0))


def roc_points(y_true: list, scores: list) -> list:
    # on commence sans aucune alerte
    points = [(0.0, 0.0)]
    # pour chaque seuil, du plus grand score au plus petit :
    #   1. transformer les scores en prédictions 0/1
    #   2. calculer la matrice de confusion
    #   3. ajouter (fpr, tpr) à points
    for threshold in sorted(
        set(scores), reverse=True
    ):  # remove duplicate scores with set, sort descending
        y_pred = [1 if score_current >= threshold else 0 for score_current in scores]
        cm = get_confusion_matrix(y_true, y_pred)
        try:
            fpr = cm["fp"] / (cm["fp"] + cm["tn"])
            tpr = cm["tp"] / (cm["tp"] + cm["fn"])
        # 1 class only present, if all 1's fpr denominator is 0 (no real 0's), if all 0's tpr denominator 0 (no real 1's)
        except ZeroDivisionError:
            raise ValueError("need samples from both classes 0 and 1")
        points.append((fpr, tpr))

    return points


y_true = [1, 1, 0, 1, 0, 0]
scores = [0.9, 0.7, 0.6, 0.4, 0.3, 0.1]
print(roc_points(y_true, scores))

y_true = [1, 1, 1, 1, 1, 1]
scores = [0.9, 0.7, 0.6, 0.4, 0.3, 0.1]
try:
    print(roc_points(y_true, scores))
except ValueError:
    pass

"""
largeur = FPR₂ − FPR₁
hauteur moyenne = (TPR₁ + TPR₂) / 2
aire = largeur × hauteur moyenne
"""


def auc_from_points(points: list) -> float:
    area = 0.0
    length = len(points)
    # parcourir les paires de points consécutifs
    # ajouter l'aire de chaque tranche
    # for area > 0 we need at least 1 pair
    # if length < 2:
    #     return area
    # we check each point i and i+1 (max i is length-2)
    # for i in range(length - 1):
    #     fpr_1, tpr_1 = points[i]
    #     fpr_2, tpr_2 = points[i + 1]
    #     width = fpr_2 - fpr_1
    #     average_height = (tpr_1 + tpr_2) / 2
    #     area += width * average_height

    # donne les paires consécutives.
    for (fpr_1, tpr_1), (fpr_2, tpr_2) in zip(points, points[1:]):
        width = fpr_2 - fpr_1
        average_height = (tpr_1 + tpr_2) / 2
        area += width * average_height

    return area


y_true = [1, 1, 0, 1, 0, 0]
points = roc_points(y_true, scores)
assert math.isclose(auc_from_points(points), 8 / 9)

from sklearn.metrics import roc_curve, roc_auc_score

fpr, tpr, thresholds = roc_curve(y_true, scores, drop_intermediate=False)
print(
    f"thresholds {thresholds}"
)  #  [inf 0.9 0.7 0.6 0.4 0.3 0.1] 1st thershold is infinity so 0 alerts (0,0)
print(list(zip(fpr, tpr)))
print(roc_auc_score(y_true, scores))

assert math.isclose(auc_from_points(points), roc_auc_score(y_true, scores))
