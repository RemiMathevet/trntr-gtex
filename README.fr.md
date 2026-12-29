*[English](README.md) | **Français***

# TRNTR-GTEX

**Un petit encodeur ouvert pour l'histologie H&E.** TRNTR-S384-GTEX v1.3 est un ViT-S/14 (22 millions de paramètres,
384 dimensions) distillé de **H-optimus-0** (Bioptimus, 1,1 milliard de paramètres) sur 1 753 lames publiques GTEx. Il a été
entraîné uniquement sur des données publiques, avec une seule carte graphique à la fois, et il encode environ 38 fois plus
vite que son maître sur processeur, et 31 fois sur une RTX 3090.

**Statut : poids de recherche.** Ce n'est pas un dispositif médical, et rien n'est validé pour le diagnostic.

## L'utiliser

```bash
pip install -r requirements.txt
python load.py          # charge le modèle et contrôle sa sortie
```

```python
from load import load, embed
model = load()                        # carte graphique si disponible, sinon processeur
cls, tokens = embed(model, patches)   # patches : uint8 RVB (N, 224, 224, 3)
                                      # cls (N, 384), tokens (N, 16, 16, 384)
```

- **Résolution :** lire des patchs de 224 px à 0,5, 1 ou 2 µm/px (×20, ×10, ×5), les trois échelles vues à l'entraînement.
- **Couleur :** donner les couleurs d'origine ; l'entraînement n'utilise pas de normalisation des couleurs.
- **Quel vecteur :** `cls` pour comparer des patchs, la moyenne des `tokens` situés dans un objet pour décrire cet objet.
- Le premier appel télécharge le code de DINOv2 (pas ses poids) par `torch.hub`.

## Ce qu'il fait bien, et moins bien

| | TRNTR-GTEX v1.3 (deux entraînements) | Même recette, sans transfert de couleur* | H-optimus-0 (maître) | H0-mini | DINOv2-S (point de départ) |
|---|---|---|---|---|---|
| Paramètres | 22 M | 22 M | 1,1 G | 86 M | 22 M |
| Tissu colorectal, 9 classes (exactitude équilibrée) | **0,919** / 0,926 | 0,725 | 0,880 | 0,816 | 0,753 |
| Métastase ganglionnaire, PCam (AUC) | **0,957** / 0,962 | 0,942 | 0,982 | 0,981 | 0,932 |
| Même tuile sous une autre coloration ou un autre scanner, plismbench (top-10 moyen) | **0,356** / 0,370 | 0,232 | 0,413 | 0,455 | 0,436 |
| 10 plus proches voisins conservés sous rotation, ×20 | **0,931** / 0,933 | 0,934 | 0,850 | 0,862 | 0,544 |
| Patchs par seconde, processeur 12 cœurs | 38 | 38 | 1,0 | 12 | 38 |
| Patchs par seconde, RTX 3090 (float16) | 2 830 | 2 830 | 91 | 991 | 2 830 |

\* Un seul entraînement ; ses cibles de jetons étaient projetées sur d'autres composantes principales.

Patchs par seconde : encodeur seul, sans lecture de lame ni décodage des tuiles.

**Les poids publiés sont ceux du premier entraînement (en gras).** Le second a fait un peu mieux sur
chaque ligne.

- **Points forts :** peu coûteux, stable quand le patch est tourné ou retourné, et bon pour nommer un tissu dont les couleurs
  ont été traitées autrement.
- **Principale faiblesse : le changement de scanner.** Sur 23 carottes de tissu jamais vues à l'entraînement, la même tuile
  numérisée sur un autre scanner est parmi les 10 plus proches dans 66 % des cas (69 % pour le second entraînement), contre 84 % pour DINOv2-S, 77 % pour le maître et
  86 % pour H0-mini. Sous une autre coloration, il fait aussi bien que DINOv2-S (31 % pour les deux ; maître 35 %). Pour apparier des
  tuiles entre scanners, prendre l'un des autres, ou garder la vitesse de TRNTR-GTEX et lui ajouter une petite tête (section suivante).
- **Le transfert de couleur aide surtout pour le scanner :** une époque de plus avec lui a fait passer ce chiffre de 47 à 68 %,
  contre 24 à 30 % pour une autre coloration.
- **Le test colorectal est un test de résistance à la couleur.** La sonde apprend sur des couleurs brutes
  (NCT-CRC-HE-100K-NONORM) et elle est jugée sur d'autres patients, dont les patchs ont été normalisés en couleur
  (CRC-VAL-HE-7K). Les lames des deux jeux viennent en partie de la même biobanque : ce test ne dit rien du passage à un autre hôpital.
- **Le tissu d'entraînement est adulte, non tumoral et post mortem** (40 sites). Il ne vaut pas une histologie normale de pièce
  opératoire : sur les 1 207 lames d'entraînement dont l'autolyse est cotée (sur 1 753), 14 % n'en montrent pas, 52 % une légère,
  25 % une modérée et 9 % une sévère. L'élève n'a jamais vu de tumeur.

## Une petite tête pour plusieurs scanners

Passer **une seule lame** sur chacun de ses scanners, recaler les images, puis ajuster cette couche linéaire. Elle envoie chaque tuile sur
la moyenne de ses vues ; l'encodeur ne change pas, et le surcoût est un produit de matrice 384 × 384.

```python
import numpy as np

def scanner_head(V, lam=0.1):         # V : (scanners, tuiles, 384), `cls` des mêmes tuiles sur chaque scanner
    X, Y = V.reshape(-1, V.shape[-1]), np.tile(V.mean(0), (len(V), 1))
    m, s = X.mean(0), X.std(0)
    Z, T = (X - m) / s, (Y - m) / s
    W = np.linalg.solve(Z.T @ Z / len(Z) + lam * np.eye(Z.shape[1]), Z.T @ T / len(Z))
    return lambda cls: (cls - m) / s @ W
```

| Même tuile sur un autre scanner, parmi les 10 plus proches | Poids publiés | Second entraînement |
|---|---|---|
| Sans tête | 66 % | 69 % |
| Sans tête, moyenne de lame retirée (aucun scan apparié) | 78 % | 81 % |
| Tête apprise sur une lame (médiane de 13 lames, une par coloration ; étendue) | 83 % (80–86 %) | 86 % (84–87 %) |
| Tête apprise sur les 13 lames | 86 % | 88 % |

- **Test :** la tête a appris sur 23 carottes de la puce à tissus PLISM et elle est jugée sur les 23 autres. Dans chaque paire de scans,
  l'un des deux scanners était nouveau pour la tête.
- **Moyenne de lame retirée :** soustraire de chaque `cls` le `cls` moyen de sa lame. L'effet sur la reconnaissance du tissu n'a pas été
  mesuré pour ce modèle.
- **Coût sur les autres tests** (tête apprise sur 13 lames) : au plus 0,014 de perdu sur les tests colorectal, PCam et rotation. Les tests
  colorectal et PCam passent par un classifieur linéaire, presque aveugle à une tête linéaire : ils disent donc peu de chose ici. Non mesuré
  pour la tête apprise sur une lame.
- **Limites :** une seule puce à tissus, à ×20 seulement, et une lame de puce porte beaucoup de tissus. Une lame à tissu unique peut faire
  moins bien.
- **La tête s'apprend sur vos propres lames.** Ne supposez pas qu'une tête apprise sur PLISM se transporte ; elle a un peu aidé sur des lames
  de chien passées sur cinq scanners.
- Les encodeurs plus gros gagnent aussi avec la tête apprise sur 13 lames : 97 % pour H0-mini, 95 % pour le maître, 91 % pour DINOv2-S.

## Comment il a été entraîné

- **Cibles du maître,** calculées une fois : jeton de classe de H-optimus-0, moyenne des jetons de patch, et cartes de jetons
  (8×8, et 16×16 à ×20), projetées sur des composantes principales ajustées
  sur les lames GTEx d'entraînement.
- **Élève :** DINOv2-S, entièrement réentraîné pendant 3 époques sur 8,66 millions de patchs ; quatre têtes linéaires, jetées
  ensuite ; la perte est la somme des (1 − similarité cosinus).
- **Couleur :** la moitié des patchs est recolorée avec la palette d'une autre lame, avec
  [CHROMA](https://github.com/RemiMathevet/ChromaV2). Les palettes viennent des lames GTEx d'entraînement et de 1 150 lames TCGA
  (quelques nombres par lame ; aucune image TCGA n'a servi).
- **Orientation :** les patchs sont tournés ou retournés au hasard, et la cible reste la sortie du maître sur le patch droit.
- **Coût :** environ 12 h pour les cibles du maître sur une A100, et 20 h par entraînement sur une L4 (Google Colab).

81 donneurs ont été tenus à part de l'entraînement. Un manuscrit décrivant la méthode et tous les bancs est en préparation.

## En cours

**Version GTEx + TCGA.** Même recette que la v1.3, mais la moitié des lames GTEx est remplacée par des lames de tumeurs TCGA
(876 lames TCGA et 877 GTEx, toutes publiques). Le calcul est en cours.

Elle ne sera publiée que si elle repère mieux les métastases ganglionnaires que la v1.3, selon un critère fixé avant
l'entraînement. Un essai court a déjà montré une contrepartie : elle suit un peu moins bien son maître sur les tissus GTEx.

## Licence et crédits

Apache 2.0. Architecture et poids initiaux : DINOv2 (Meta AI, Apache 2.0). Distillé de H-optimus-0 (Bioptimus, Apache 2.0) ;
ce projet n'est ni affilié à Bioptimus ni soutenu par Bioptimus. Images d'entraînement : GTEx (CC BY 4.0) ; « We acknowledge
the GTEx Consortium ». Voir `NOTICE`.

Code et documentation écrits avec Claude (Anthropic), sous la direction de Rémi Mathevet.
