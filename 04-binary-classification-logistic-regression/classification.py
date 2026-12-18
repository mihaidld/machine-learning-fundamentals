import logging

logger = logging.getLogger(__name__)

"""
Exercice 1 : les bases (à la main)

Sur 1 000 clients, 100 vont résilier. Le modèle en signale 150, dont 60 vont réellement résilier.

Construis la matrice de confusion.
tp+fp=150
tp=60 => fp=150-60=90
tp+fp+tn+fn=1000
tp+fn=100=>fn=100-60=40
tn=1000-150-40=810

Calcule accuracy, précision, rappel, F1 et FPR.

Compare avec un modèle qui répond toujours « ne résilie pas ».

Explique le résultat en trois phrases.
Le 2e modele baseline quin predit toujours negatif (ne resilie pas) si on regarde juste le accuracy
predit mieux 90% que le 1er modele (qui s'efforce de trouver les potentielles resiliations) 87%.
Mais en realite le 2e modele ne detecte aucune resiliation, se trompe moins grace au fait qu'il y a
juste 90% des clients qui ne resilient pas a ce moment.
Dans le futur si cela changeait et on arrivait a 50% de resiliations le 1er modele en detecterait une partie (60%),
meme s'il leverait aussi de fausses alertes (40% des alertes sont justes), mais le 2e modele ne detecterait rien.

Explique le résultat à un responsable commercial en trois phrases.
Sur 10 clients qui vont partir, avec le premier modele on détecte 6, avec le 2e modele on ne detecte aucun.
Sur 10 alertes, avec le 1er modele 4 sont justes, mais avec le 2e modele il n'y a aucune alerte.
Le 2e modele ne detecte aucun client a risque, meme si son accuracy est de 90%.
One peut garder ce modele si le cout de retention d'un client qui ne partait pas (prix d'un appel ou offre commercial)
en cas de fausse alerte est inferieur au gain d'un client conserve

Calcul 1er modele 50% des resiliations
Sur 1 000 clients, 500 vont résilier. Le rappel (60 %) et le FPR (10 %) ne changent pas
tn+fp= 500
tp+fn=500
tp/(tp+fn) = 0.6
fp/(fp+tn) = 0.1
fn=200
tp=300
fp=50
tn=450
precision=300/350=85%
"""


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


cm = {"tp": 60, "fp": 90, "fn": 40, "tn": 810}
print(f"metrics 1st model: {compute_metrics(cm)} fpr {cm['fp']/(cm['fp'] + cm['tn'])}")

# 2nd model predicts only class 0
"""
Sur 1 000 clients, 100 vont résilier. Le modèle en signale 0
"""
cm_baseline = {"tp": 0, "fp": 0, "fn": 100, "tn": 900}
print(
    f"metrics baseline model: {compute_metrics(cm_baseline)} fpr {cm_baseline['fp']/(cm_baseline['fp'] + cm_baseline['tn'])}"
)


"""
Exercice 2 : application (choisir un seuil)
Il s'agit de fraudes : un FN coûte 500 €, un FP coûte 50 €, une bonne décision 0 €.

Écris une fonction qui renvoie le seuil de coût minimal et ce coût.
Inclus le cas « aucune alerte ».
Que devient le seuil si un FP coûte 500 € et un FN 50 € ? Explique.
"""
y_true = [1, 0, 1, 1, 0, 0, 1, 0, 0, 0]
scores = [0.95, 0.85, 0.78, 0.66, 0.60, 0.45, 0.40, 0.30, 0.20, 0.05]


def get_threshold(
    y_true: list, scores: list, cost_fn=500, cost_fp=50
) -> tuple[float, int]:
    """
    NB: un coût identique à un seuil plus bas ne remplace pas le précédent,
    donc on garde le seuil le plus haut, avec moins d'alertes.
    """
    # on commence sans aucune alerte
    # pour chaque seuil, du plus grand score au plus petit :
    #   1. transformer les scores en prédictions 0/1
    #   2. calculer la matrice de confusion
    #   3. mettre a jour threshold and cost

    # add inf threshold with 0 alerts
    best_threshold = float("inf")
    best_cost = float("inf")
    thresholds = [float("inf")] + sorted(set(scores), reverse=True)
    for threshold in thresholds:
        y_pred = [1 if score_current >= threshold else 0 for score_current in scores]
        cm = get_confusion_matrix(y_true, y_pred)
        cost = cm["fn"] * cost_fn + cm["fp"] * cost_fp
        logger.error(f"for threshold {threshold} cost is {cost}")
        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold
    # replace best_cost inf to 0 and signal threshold higher than all scores in case of 0 alerts
    # baseline always predicts 0
    return (best_threshold, best_cost)


"""
Seuil 0.5
y_true = [1,    0,    1,    1,    0,    0,    1,    0,    0,    0]
scores = [0.95, 0.85, 0.78, 0.66, 0.60, 0.45, 0.40, 0.30, 0.20, 0.05]
TP=3, FP=2, FN=1, TN=4
cost = 500*1+50*2=600

"""

# cost_fn=500, cost_fp=50
print(get_threshold(y_true, scores, cost_fn=500, cost_fp=50))  # (0.4, 150)

"""
avec un fn qui coute cher et fp qui coute peu cher on a interet a conserver des clients donc
on se permet d'avoir de fausses alertes et un seuil plus bas pour ne manquer que tres peu de clients
qui vont resilier donc le seuil va etre plutot bas.
avec un fn qui coute peu cher et fp qui coute cher on a interet a ne pas lancer de fausses alertes,
meme si on rate des clients qui vont resilier donc on met un seuil haut pour soulever une alerte 
seulement si on est presque sur qu'il va resilier.
"""
# cost_fn=50, cost_fp=500
print(get_threshold(y_true, scores, cost_fn=50, cost_fp=500))  # (0.95, 150)

"""
On choisit ici le seuil sur 10 exemples et on mesures le coût sur ces mêmes 10. 
Parmi les 10 en plus il y a un score de 0.85 qui en realite c'est 0 et un 
score de 0.4 qui est reel 1. Ce sont des disparites fortes.
Il y a trop peu d'exemples pour faire une estimation du coût en production.
Il faut ausi choisir le seuil sur un jeu de validation, 
puis mesurer une seule fois sur un jeu de test que le choix n'a jamais vu.
"""
