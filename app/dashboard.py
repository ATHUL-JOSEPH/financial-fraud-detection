from datetime import datetime
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

NORMAL_PRESET: dict[str, Any] = {
    "TransactionAmt": 100.0,
    "ProductCD": "R",
    "card1": 6481.0,
    "card2": 111.0,
    "card3": 150.0,
    "card4": "visa",
    "card5": 226.0,
    "card6": "debit",
    "addr1": 494.0,
    "addr2": 87.0,
    "P_emaildomain": "gmail.com",
    "R_emaildomain": "anonymous.com",
    "TransactionDT": 127355.0,
}

HIGH_RISK_PRESET: dict[str, Any] = {
    "TransactionAmt": 83.74,
    "ProductCD": "C",
    "card1": 4504.0,
    "card2": 500.0,
    "card3": 185.0,
    "card4": "mastercard",
    "card5": 219.0,
    "card6": "credit",
    "addr1": None,
    "addr2": None,
    "P_emaildomain": "gmail.com",
    "R_emaildomain": "gmail.com",
    "TransactionDT": 161957.0,
}

PRODUCT_OPTIONS = ["W", "C", "R", "H", "S"]
CARD4_OPTIONS = ["", "visa", "mastercard", "american express", "discover"]
CARD6_OPTIONS = ["", "debit", "credit", "debit or credit", "charge card"]

DECISION_STYLES = {
    "APPROVE": {
        "bg": "#DCFCE7",
        "border": "#16A34A",
        "text": "#14532D",
        "label": "APPROVE — Low Risk Transaction",
    },
    "FLAG_FOR_REVIEW": {
        "bg": "#FEF3C7",
        "border": "#D97706",
        "text": "#78350F",
        "label": "FLAG_FOR_REVIEW — Elevated Risk, Analyst Verification Required",
    },
    "BLOCK": {
        "bg": "#FEE2E2",
        "border": "#DC2626",
        "text": "#7F1D1D",
        "label": "BLOCK — High Fraud Risk Detected",
    },
}


def init_state() -> None:
    """Initialize session state keys for form inputs, predictions, and audit log."""
    for key, value in NORMAL_PRESET.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "transaction_log" not in st.session_state:
        st.session_state["transaction_log"] = []
    if "next_tx_num" not in st.session_state:
        st.session_state["next_tx_num"] = 1


def apply_preset(preset: dict[str, Any]) -> None:
    """Populate simulator input keys from a preset dictionary."""
    for key, value in preset.items():
        st.session_state[key] = value


def build_payload() -> dict[str, Any]:
    """Build JSON payload matching the FastAPI /predict schema."""
    def empty_to_none(val: str) -> str | None:
        cleaned = val.strip()
        return cleaned if cleaned else None

    return {
        "TransactionAmt": float(st.session_state["TransactionAmt"]),
        "ProductCD": st.session_state["ProductCD"],
        "card1": float(st.session_state["card1"]),
        "card2": st.session_state["card2"],
        "card3": st.session_state["card3"],
        "card4": empty_to_none(st.session_state["card4"]),
        "card5": st.session_state["card5"],
        "card6": empty_to_none(st.session_state["card6"]),
        "addr1": st.session_state["addr1"],
        "addr2": st.session_state["addr2"],
        "P_emaildomain": empty_to_none(st.session_state["P_emaildomain"]),
        "R_emaildomain": empty_to_none(st.session_state["R_emaildomain"]),
        "TransactionDT": float(st.session_state["TransactionDT"]),
    }


def render_decision_banner(decision: str) -> None:
    """Render a color-coded banner for the model decision."""
    style = DECISION_STYLES.get(
        decision,
        {
            "bg": "#E5E7EB",
            "border": "#6B7280",
            "text": "#111827",
            "label": decision,
        },
    )
    st.markdown(
        f"""
        <div style="
            background-color: {style['bg']};
            border-left: 6px solid {style['border']};
            color: {style['text']};
            padding: 1rem 1.25rem;
            border-radius: 0.5rem;
            font-weight: 700;
            font-size: 1.05rem;
            margin-top: 0.5rem;
            margin-bottom: 1rem;
        ">
            {style['label']}
        </div>
        """,
        unsafe_allow_html=True,
    )


def update_review_status(tx_id: str, status: str) -> None:
    """Update the analyst review status for a logged transaction."""
    for entry in st.session_state["transaction_log"]:
        if entry["Transaction"] == tx_id:
            entry["Analyst Status"] = status
            break


def main() -> None:
    st.set_page_config(
        page_title="Intelligent Financial Fraud Detection Platform",
        page_icon="🛡️",
        layout="wide",
    )
    init_state()

    st.title("Intelligent Financial Fraud Detection Platform")
    st.caption("Real-time transaction risk scoring powered by XGBoost & FastAPI")

    preset_col1, preset_col2, _ = st.columns([1, 1, 3])
    with preset_col1:
        st.button(
            "Load Normal Purchase",
            on_click=apply_preset,
            args=(NORMAL_PRESET,),
            use_container_width=True,
        )
    with preset_col2:
        st.button(
            "Load High-Risk Fraud",
            on_click=apply_preset,
            args=(HIGH_RISK_PRESET,),
            use_container_width=True,
        )

    st.subheader("Transaction Simulator")
    with st.form("transaction_simulator_form"):
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.number_input("TransactionAmt", min_value=0.0, step=1.0, format="%.2f", key="TransactionAmt")
            st.selectbox("ProductCD", PRODUCT_OPTIONS, key="ProductCD")
            st.number_input("TransactionDT", min_value=0.0, step=60.0, format="%.0f", key="TransactionDT")

        with c2:
            st.number_input("card1", min_value=0.0, step=1.0, format="%.0f", key="card1")
            st.number_input("card2 (optional)", min_value=0.0, step=1.0, format="%.1f", key="card2")
            st.number_input("card3 (optional)", min_value=0.0, step=1.0, format="%.1f", key="card3")

        with c3:
            st.selectbox("card4 (optional)", CARD4_OPTIONS, key="card4")
            st.number_input("card5 (optional)", min_value=0.0, step=1.0, format="%.1f", key="card5")
            st.selectbox("card6 (optional)", CARD6_OPTIONS, key="card6")

        with c4:
            st.number_input("addr1 (optional)", min_value=0.0, step=1.0, format="%.1f", key="addr1")
            st.number_input("addr2 (optional)", min_value=0.0, step=1.0, format="%.1f", key="addr2")
            st.text_input("P_emaildomain (optional)", key="P_emaildomain")
            st.text_input("R_emaildomain (optional)", key="R_emaildomain")

        submitted = st.form_submit_button("Analyze Transaction", type="primary", use_container_width=True)

    if submitted:
        payload = build_payload()
        try:
            response = requests.post(API_URL, json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
            st.session_state["last_result"] = result

            tx_num = st.session_state["next_tx_num"]
            st.session_state["next_tx_num"] += 1
            st.session_state["transaction_log"].insert(
                0,
                {
                    "Transaction": f"TX-{tx_num:04d}",
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Amount ($)": round(payload["TransactionAmt"], 2),
                    "ProductCD": payload["ProductCD"],
                    "card1": int(payload["card1"]),
                    "card4": payload["card4"] or "missing",
                    "Fraud Probability": f"{result['fraud_probability'] * 100:.2f}%",
                    "Decision": result["decision"],
                    "Analyst Status": "Pending Review",
                },
            )
        except requests.exceptions.ConnectionError:
            st.error(
                f"Could not connect to prediction API at {API_URL}. "
                "Start the FastAPI server with `uvicorn app.api:app --reload`."
            )
        except requests.exceptions.RequestException as exc:
            st.error(f"Prediction request failed: {exc}")

    if st.session_state["last_result"] is not None:
        result = st.session_state["last_result"]
        prob_pct = result["fraud_probability"] * 100

        st.subheader("Risk Assessment Result")
        m_col1, m_col2 = st.columns([1, 3])
        with m_col1:
            st.metric("Fraud Probability", f"{prob_pct:.2f}%")
        with m_col2:
            render_decision_banner(result["decision"])

    st.subheader("Session Log of Reviewed Transactions")
    log = st.session_state["transaction_log"]
    if not log:
        st.info("No transactions analyzed in this session yet.")
    else:
        st.dataframe(pd.DataFrame(log), use_container_width=True, hide_index=True)

        st.markdown("#### Analyst Review Actions")
        for entry in log:
            tx_id = entry["Transaction"]
            row_cols = st.columns([3, 1.5, 1.5, 1.5])
            with row_cols[0]:
                st.write(
                    f"**{tx_id}** | ${entry['Amount ($)']:.2f} | {entry['ProductCD']} | "
                    f"{entry['Fraud Probability']} ({entry['Decision']})"
                )
            with row_cols[1]:
                st.write(f"Status: **{entry['Analyst Status']}**")
            with row_cols[2]:
                st.button(
                    "Confirm Fraud",
                    key=f"fraud_{tx_id}",
                    on_click=update_review_status,
                    args=(tx_id, "Confirmed Fraud"),
                    use_container_width=True,
                )
            with row_cols[3]:
                st.button(
                    "Mark Safe",
                    key=f"safe_{tx_id}",
                    on_click=update_review_status,
                    args=(tx_id, "Marked Safe"),
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
