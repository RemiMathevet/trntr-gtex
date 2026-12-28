*[English](README.md) | **Français***

# NAViT : Not Another Vision Transformer

*« Pas encore un transformeur de vision » : le dépôt de l'encodeur TRNTR-GTEX. Sans lien avec
[NaViT](https://arxiv.org/abs/2307.06304) (Google DeepMind), un transformeur de vision pour images en résolution native.*

**Un petit encodeur ouvert pour l'histologie H&E.** TRNTR-S384-GTEX v1.3 est un ViT-S/14 (22 millions de paramètres,
384 dimensions) distillé de **H-optimus-0** (Bioptimus, 1,1 milliard de paramètres) sur 1 753 lames publiques GTEx. Il a été
entraîné uniquement sur des données publiques, avec une seule carte graphique à la fois, et il encode environ 38 fois plus
vite que son maître sur processeur.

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
| Patchs par seconde, processeur 12 cœurs | 38 | 38 | 1,0 | 12 | non mesuré |

\* Un seul entraînement, avec l'ancienne projection des cibles de jetons (voir plus bas).

**Les poids publiés sont ceux du premier entraînement (en gras),** comme pour la version 1.2. Le second a fait un peu mieux sur
chaque ligne.

- **Points forts :** peu coûteux, stable quand le patch est tourné ou retourné, et bon pour nommer un tissu dont les couleurs
  ont été traitées autrement.
- **Principale faiblesse : le changement de scanner.** Sur 23 carottes de tissu jamais vues à l'entraînement, la même tuile
  numérisée sur un autre scanner est parmi les 10 plus proches dans 66 % des cas (69 % pour le second entraînement), contre 84 % pour DINOv2-S, 77 % pour le maître et
  86 % pour H0-mini. Sous une autre coloration, il fait aussi bien que DINOv2-S (31 % pour les deux ; maître 35 %). Pour apparier des
  tuiles entre scanners, mieux vaut l'un des autres.
- **Le transfert de couleur aide surtout pour le scanner :** une époque de plus avec lui a fait passer ce chiffre de 47 à 68 %,
  contre 24 à 30 % pour une autre coloration.
- **Le test colorectal est un test de résistance à la couleur.** La sonde apprend sur des couleurs brutes
  (NCT-CRC-HE-100K-NONORM) et elle est jugée sur d'autres patients, dont les patchs ont été normalisés en couleur
  (CRC-VAL-HE-7K). Les lames des deux jeux viennent en partie de la même biobanque : ce test ne dit rien du passage à un autre hôpital.
- **Le tissu d'entraînement est normal et adulte** (40 sites, post mortem). L'élève n'a jamais vu de tumeur.

## Comment il a été entraîné

- **Cibles du maître,** calculées une fois : jeton de classe de H-optimus-0, moyenne des jetons de patch, et cartes de jetons
  (8×8, et 16×16 à ×20), projetées sur des composantes principales.
- **Ce qui change depuis la version 1.2 :** cette projection, maintenant ajustée sur les seules lames GTEx d'entraînement. Les cibles
  de jetons sont aussi stockées en 8 bits, et les cartes graphiques sont différentes. Les scores restent au même niveau.
- **Élève :** DINOv2-S, entièrement réentraîné pendant 3 époques sur 8,66 millions de patchs ; quatre têtes linéaires, jetées
  ensuite ; la perte est la somme des (1 − similarité cosinus).
- **Couleur :** la moitié des patchs est recolorée avec la palette d'une autre lame, avec
  [CHROMA](https://github.com/RemiMathevet/ChromaV2). Les palettes viennent des lames GTEx d'entraînement et de 1 150 lames TCGA
  (quelques nombres par lame ; aucune image TCGA n'a servi).
- **Orientation :** les patchs sont tournés ou retournés au hasard, et la cible reste la sortie du maître sur le patch droit.
- **Coût :** environ 12 h pour les cibles du maître sur une A100, et 20 h par entraînement sur une L4 (Google Colab).

81 donneurs ont été tenus à part de l'entraînement. Un manuscrit décrivant la méthode et tous les bancs est en préparation.

## Licence et crédits

Apache 2.0. Architecture et poids initiaux : DINOv2 (Meta AI, Apache 2.0). Distillé de H-optimus-0 (Bioptimus, Apache 2.0) ;
ce projet n'est ni affilié à Bioptimus ni soutenu par Bioptimus. Images d'entraînement : GTEx (CC BY 4.0) ; « We acknowledge
the GTEx Consortium ». Voir `NOTICE`.

Code et documentation écrits avec Claude (Anthropic), sous la direction de Rémi Mathevet.
