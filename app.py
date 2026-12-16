import streamlit as st

st.set_page_config(
    page_title="FraudGuard",
    page_icon="🛡️",
    layout="wide"
)

st.sidebar.title("FraudGuard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyse des transactions",
        "Transactions suspectes",
        "Performances des modèles"
    ]
)

st.title("FraudGuard")
st.caption("Intelligent Banking Fraud Detection System")

if page == "Dashboard":
    st.header("Tableau de bord")
    st.info("Importez des transactions pour commencer.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Transactions", 0)
    col2.metric("Normales", 0)
    col3.metric("Suspectes", 0)
    col4.metric("Taux de suspicion", "0 %")

elif page == "Analyse des transactions":
    st.header("Analyse des transactions")

    fichier = st.file_uploader(
        "Importer un fichier CSV",
        type=["csv"]
    )

    if fichier is not None:
        st.success("Fichier reçu avec succès.")

elif page == "Transactions suspectes":
    st.header("Transactions suspectes")
    st.info("Aucune transaction analysée.")

elif page == "Performances des modèles":
    st.header("Comparaison des modèles")
    st.info("Les modèles ne sont pas encore entraînés.")

st.sidebar.divider()
st.sidebar.caption("Master MD3SI — Python Avancé")