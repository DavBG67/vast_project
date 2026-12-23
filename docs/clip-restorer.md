# Restauration locale de clips (`clip_restorer`)

Entrée 360p à 720p (ou ancienne vidéo déjà agrandie), sortie 1080p, tout en local.

Double-cliquez sur `restaurer.bat` : une page s'ouvre dans le navigateur (diagnostic, comparaison avant/après,
restauration et suivi). Elle n'est accessible que depuis ce PC. Gardez la fenêtre noire ouverte pendant le travail.
Le dossier proposé par défaut se change dans la page, ou avec `CLIP_VIDEO_DIR`.

## Comparer avec l'original

Le bouton « Comparer la version restaurée » (ou `.\restaurer.bat comparer clip.webm [autre.mp4]`) lit les deux vidéos
ensemble, à la taille de l'originale ou ajustées à l'écran, côte à côte ou superposées. Une image n'apparaît que si
l'originale et la restaurée correspondent au même instant ; les bandes noires coupées sont remises en place.
Pour changer de vidéo, déposez un fichier sur l'écran de gauche (originale) ou de droite (restaurée), ou les deux d'un
coup. Une vidéo d'un dossier inconnu est copiée dans `data/cache/deposees`, vidé à chaque lancement.
Molette : zoomer. ← → : image par image. Il faut Chrome ou Edge à jour, et des fichiers que le navigateur sait lire.

## En ligne de commande

```powershell
.\restaurer.bat analyser  "K:\Video\videos\clip.webm"
.\restaurer.bat apercu    "K:\Video\videos\clip.webm" --debut 1:15 --duree 6
.\restaurer.bat restaurer "K:\Video\videos\clip.webm"
```

Le résultat est écrit à côté de la source (`-apercu.mp4`, `-restaure.mp4`) ou à l'endroit donné par `-o`.
Un fichier existant n'est remplacé qu'avec `--ecraser` ; la page, elle, choisit toujours un nom libre.

| Option | Effet |
|---|---|
| `--hauteur-reelle 480` | Obligatoire au-delà de 900 lignes : taille d'origine d'une vidéo déjà agrandie |
| `--deblocage auto\|toujours\|jamais` | DPIR sur les plans très compressés seulement (défaut), partout ou nulle part |
| `--debruitage auto\|0\|1-50` | Débruitage des plans bruités (défaut), jamais, ou force imposée partout |
| `--grain 0` | Supprime le grain fin (défaut 4) |
| `--doubler-fps` | Crée une image entre deux (25 → 50 images/s), pour les sources à 30 images/s ou moins |
| `--garder-bandes` | Ne coupe pas les bandes noires |
| `--hauteur 720\|1080\|1440` | Hauteur de sortie |
| `--codec hevc` | HEVC 10 bits, meilleur sur les dégradés |

## Chaîne

1. Diagnostic : format, bandes noires, plans, grille de blocs 8x8 et bruit par plan (mis en cache dans `data/cache`).
2. DPIR sur les plans dont l'indice de blocs atteint 0,25, DRUNet sur ceux dont le bruit atteint 1,5 (force
   croissante avec le bruit mesuré). Les clips YouTube examinés restent sous 0,8 : la compression a déjà effacé leur bruit.
3. Agrandissement par 2x-LiveActionV1-SPAN, puis Lanczos vers la taille finale.
4. En option, doublement de la cadence par RIFE 4.6. Aux coupes, aux flashs et entre deux images identiques, l'image
   est répétée : la mélanger donnerait une bouillie.
5. Lissage des dégradés, grain fin, encodage. L'audio est copié si le format le permet (l'Opus reste intact en
   `.mkv`, il est converti en AAC dans un `.mp4`).

## Prérequis

FFmpeg, VapourSynth avec ffms2, placebo et vsmlrt (DirectML, modèles DPIR et RIFE 4.6), et `python` avec NumPy. Chemins modifiables par
`CLIP_VSPIPE`, `CLIP_VSMLRT_DIR`, `CLIP_SPAN_MODEL`, `CLIP_CACHE_DIR`.

Le modèle ([fiche](https://openmodeldb.info/models/2x-LiveActionV1-SPAN)) va dans `data/models/`, hors Git.
Licence CC-BY-NC-SA-4.0 : pas d'usage commercial.

## Limites connues

- Un seul nettoyeur par vidéo (mémoire graphique) : si des plans sont bruités, le déblocage automatique est désactivé.
- Les visages très dégradés et le flou d'origine ne sont pas reconstruits.
- Un faux 1080p n'est pas détecté automatiquement : les mesures essayées confondaient vrais et faux.
- Doublement : les images inventées peuvent baver sur un geste très rapide ; les saccades de l'original restent.
- L'entrelacement est signalé, pas corrigé. HDR et vidéos pivotées sont refusés.
