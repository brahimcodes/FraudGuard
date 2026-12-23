# FraudGuard — Phase 06

Ce pack contient uniquement les fichiers d'intégration, pas les phases précédentes.

Copier app.py, src/predict.py, tests/test_prediction.py et
scripts/create_demo_csv.py dans le dépôt existant, en conservant les chemins.
Sauvegarder la version ancienne de app.py si elle contient des changements utiles.

Depuis la racine FraudGuard sous PowerShell :

```powershell
.\.venv\Scripts\python.exe -m pip show streamlit
.\.venv\Scripts\python.exe -m scripts.create_demo_csv
.\.venv\Scripts\python.exe -m pytest tests/test_prediction.py -v
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Le script de démonstration nécessite les données locales de la phase 03 et
la fonction load_test_data(ROOT) de la phase 05. Si ces éléments manquent,
importer un autre CSV valide avec les 30 variables originales.

Le fichier models/best_model.joblib est chargé uniquement depuis le dépôt
local de confiance. Il ne faut pas fournir de fichiers joblib externes.

Les figures et métriques de la page Performance proviennent des outputs de
la phase 05. Le score est non calibré ; Class n'est jamais transmis au modèle.
Le lot de démonstration est enrichi en fraudes et ne constitue pas un nouveau
test représentatif. Aucun appel à fit() dans l'application.

Ne pas publier le dataset, les CSV de transactions ni les fichiers joblib
dans un commit. Ajouter uniquement les fichiers d'intégration souhaités.
