
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_model, predict_transactions


# ==================================================
# 1. CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FraudGuard",
    page_icon="🛡️",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


# ==================================================
# 2. CHARGEMENT DU MODELE
# ==================================================

@st.cache_resource
def get_model():
    return load_model()


# ==================================================
# 3. INITIALISATION DE LA SESSION
# ==================================================

if "results" not in st.session_state:
    st.session_state.results = None


# ==================================================
# 4. MENU DE NAVIGATION
# ==================================================

st.sidebar.title("🛡️ FraudGuard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyse des transactions",
        "Transactions suspectes",
        "Performances des modèles"
    ]
)

st.title("🛡️ FraudGuard")
st.caption("Intelligent Banking Fraud Detection System")

st.sidebar.divider()
st.sidebar.caption("Master MD3SI — Python Avancé")


# ==================================================
# 5. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("Tableau de bord")

    results = st.session_state.results

    if results is None:

        st.info("Importez un fichier CSV pour commencer l'analyse.")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Transactions", 0)
        col2.metric("Normales", 0)
        col3.metric("Suspectes", 0)
        col4.metric("Taux de suspicion", "0 %")

    else:

        total = len(results)
        suspicious = int((results["Prediction"] == 1).sum())
        normal = total - suspicious
        rate = suspicious / total * 100 if total else 0

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Transactions", total)
        col2.metric("Normales", normal)
        col3.metric("Suspectes", suspicious)
        col4.metric("Taux de suspicion", f"{rate:.2f} %")

        st.subheader("Répartition des transactions")

        distribution = pd.DataFrame({
            "Type": ["Normales", "Suspectes"],
            "Nombre": [normal, suspicious]
        })

        st.bar_chart(
            distribution.set_index("Type")
        )

        st.subheader("Dernières transactions analysées")

        st.dataframe(
            results[["Prediction", "Fraud_Score", "Status"]].tail(10),
            use_container_width=True
        )


# ==================================================
# 6. ANALYSE DES TRANSACTIONS
# ==================================================

elif page == "Analyse des transactions":

    st.header("Analyse des transactions")

    st.write(
        "Importez un fichier CSV contenant les 30 variables "
        "originales : Time, V1 à V28 et Amount."
    )

    fichier = st.file_uploader(
        "Importer un fichier CSV",
        type=["csv"]
    )

    if fichier is not None:

        st.success("Fichier importé avec succès.")

        try:

            data = pd.read_csv(fichier)

            st.subheader("Aperçu des données")

            st.dataframe(
                data.head(),
                use_container_width=True
            )

            st.write(f"Nombre de lignes : {len(data)}")
            st.write(f"Nombre de colonnes : {len(data.columns)}")

            if st.button("Lancer la détection", type="primary"):

                with st.spinner("Analyse des transactions en cours..."):

                    model = get_model()

                    results = predict_transactions(
                        data,
                        model=model
                    )

                    st.session_state.results = results

                st.success("Analyse terminée avec succès !")

        except Exception as e:

            st.error(f"Erreur lors de l'analyse : {e}")

    if st.session_state.results is not None:

        results = st.session_state.results

        st.subheader("Résultats de l'analyse")

        st.dataframe(
            results,
            use_container_width=True
        )

        csv = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Télécharger les résultats CSV",
            data=csv,
            file_name="fraudguard_results.csv",
            mime="text/csv"
        )


# ==================================================
# 7. TRANSACTIONS SUSPECTES
# ==================================================

elif page == "Transactions suspectes":

    st.header("Transactions suspectes")

    results = st.session_state.results

    if results is None:

        st.info("Aucune transaction analysée pour le moment.")

    else:

        suspicious = results[
            results["Prediction"] == 1
        ]

        st.metric(
            "Nombre de transactions suspectes",
            len(suspicious)
        )

        if suspicious.empty:

            st.success("Aucune transaction suspecte détectée.")

        else:

            st.warning(
                "Ces transactions sont signalées comme suspectes "
                "par le modèle. Elles doivent être vérifiées."
            )

            st.dataframe(
                suspicious,
                use_container_width=True
            )

            csv = suspicious.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Télécharger les transactions suspectes",
                data=csv,
                file_name="transactions_suspectes.csv",
                mime="text/csv"
            )


# ==================================================
# 8. PERFORMANCES DES MODELES
# ==================================================

elif page == "Performances des modèles":

    st.header("Performances du meilleur modèle")

    metrics_file = METRICS_DIR / "best_model_test_results.csv"

    if metrics_file.exists():

        metrics = pd.read_csv(metrics_file)

        if not metrics.empty:

            best = metrics.iloc[0]

            st.subheader("Random Forest avec SMOTE optimisé")

            col1, col2, col3 = st.columns(3)

            col1.metric("Accuracy", f"{best['accuracy'] * 100:.2f} %")
            col2.metric("Precision", f"{best['precision'] * 100:.2f} %")
            col3.metric("Recall", f"{best['recall'] * 100:.2f} %")

            col4, col5, col6 = st.columns(3)

            col4.metric("F1-score", f"{best['f1'] * 100:.2f} %")
            col5.metric("ROC-AUC", f"{best['roc_auc'] * 100:.2f} %")
            col6.metric(
                "Average Precision",
                f"{best['average_precision'] * 100:.2f} %"
            )

            st.subheader("Résultats détaillés")

            st.dataframe(
                metrics,
                use_container_width=True
            )

    else:

        st.warning("Fichier des métriques introuvable.")

    st.divider()

    st.subheader("Graphiques des performances")

    figures = [
        ("model_performance.png", "Performance des modèles"),
        ("best_model_confusion_matrix.png", "Matrice de confusion"),
        ("test_roc_curves.png", "Courbes ROC"),
        ("test_precision_recall_curves.png", "Courbes précision-rappel"),
        ("test_model_comparison.png", "Comparaison des modèles"),
        ("classification_errors.png", "Erreurs de classification")
    ]

    for i in range(0, len(figures), 2):

        col1, col2 = st.columns(2)

        for column, figure in zip(
            [col1, col2],
            figures[i:i + 2]
        ):

            image_path = FIGURES_DIR / figure[0]

            with column:

                if image_path.exists():

                    st.image(
                        str(image_path),
                        caption=figure[1],
                        use_container_width=True
                    )

                else:

                    st.warning(
                        f"Graphique introuvable : {figure[0]}"
                    )
