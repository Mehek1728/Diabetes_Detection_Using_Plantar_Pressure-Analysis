import json
import os
from typing import Any, Dict, Optional

import requests
import streamlit as st

st.set_page_config(
    page_title="Diabetic Report Analyzer",
    page_icon="🩺",
    layout="wide",
)


# =========================
# Config
# =========================
ANALYSIS_API_URL = os.getenv("ANALYSIS_API_URL", "https://n8n-q2fk.srv1634022.hstgr.cloud/webhook/pdf_report_extraction")
LLM_API_URL = os.getenv("LLM_API_URL", "http://localhost:8000/predict")
SUMMARY_API_URL = os.getenv("SUMMARY_API_URL", "https://n8n-q2fk.srv1634022.hstgr.cloud/webhook/dia_summary")
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "120"))


# =========================
# Helpers
# =========================
def safe_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def gender_to_label(value: Any) -> str:
    mapping = {0: "Female", 1: "Male"}
    return mapping.get(value, safe_str(value))


def binary_to_yes_no(value: Any) -> str:
    mapping = {0: "No", 1: "Yes"}
    return mapping.get(value, safe_str(value))


def asymmetry_to_label(value: Any) -> str:
    mapping = {0: "Normal symmetry", 1: "Abnormal asymmetry detected"}
    return mapping.get(value, safe_str(value))


def arch_class_to_label(value: Any) -> str:
    mapping = {0: "cavus", 1: "normal", 2: "flat"}
    return mapping.get(value, safe_str(value))


def transform_for_llm(api_json):
    return {
        "age": str(api_json.get("age", "")),
        "gender": str(api_json.get("gender", "")),
        "features_weight_kg": str(api_json.get("weight_kg", "")),
        "features_height_cm": str(api_json.get("height_cm", "")),
        "features_bmi": str(api_json.get("bmi", "")),
        "features_test_condition_wide_based": str(api_json.get("test_condition_wide_based", "")),
        "features_test_condition_eyes_open": str(api_json.get("test_condition_eyes_open", "")),
        "features_weight_dist_left_pct": str(api_json.get("weight_dist_left_pct", "")),
        "features_weight_dist_right_pct": str(api_json.get("weight_dist_right_pct", "")),
        "features_lr_weight_diff_pct": str(api_json.get("lr_weight_diff_pct", "")),
        "features_pressure_asymmetry_pct": str(api_json.get("pressure_asymmetry_pct", "")),
        "features_asymmetry_flag": str(api_json.get("asymmetry_flag", "")),
        "features_max_pressure_left_kpa": str(api_json.get("max_pressure_left_kpa", "")),
        "features_max_pressure_right_kpa": str(api_json.get("max_pressure_right_kpa", "")),
        "features_max_pressure_diff_kpa": str(api_json.get("max_pressure_diff_kpa", "")),
        "features_max_pressure_ratio_lr": str(api_json.get("max_pressure_ratio_lr", "")),
        "features_arch_index_left": str(api_json.get("arch_index_left", "")),
        "features_arch_index_right": str(api_json.get("arch_index_right", "")),
        "features_arch_index_diff": str(api_json.get("arch_index_diff", "")),
        "features_arch_class_left": str(api_json.get("arch_class_left", "")),
        "features_arch_class_right": str(api_json.get("arch_class_right", "")),
        "features_forefoot_pct_left": str(api_json.get("forefoot_pct_left", "")),
        "features_hindfoot_pct_left": str(api_json.get("hindfoot_pct_left", "")),
        "features_forefoot_pct_right": str(api_json.get("forefoot_pct_right", "")),
        "features_hindfoot_pct_right": str(api_json.get("hindfoot_pct_right", "")),
        "features_ff_hf_ratio_left": str(api_json.get("ff_hf_ratio_left", "")),
        "features_ff_hf_ratio_right": str(api_json.get("ff_hf_ratio_right", "")),
        "features_foot_length_left_cm": str(api_json.get("foot_length_left_cm", "")),
        "features_foot_length_right_cm": str(api_json.get("foot_length_right_cm", "")),
        "features_foot_length_diff_cm": str(api_json.get("foot_length_diff_cm", "")),
        "features_forefoot_width_left_cm": str(api_json.get("forefoot_width_left_cm", "")),
        "features_forefoot_width_right_cm": str(api_json.get("forefoot_width_right_cm", "")),
        "features_forefoot_width_diff_cm": str(api_json.get("forefoot_width_diff_cm", "")),
        "features_hindfoot_width_left_cm": str(api_json.get("hindfoot_width_left_cm", "")),
        "features_hindfoot_width_right_cm": str(api_json.get("hindfoot_width_right_cm", "")),
        "features_hindfoot_width_diff_cm": str(api_json.get("hindfoot_width_diff_cm", "")),
        "features_hindfoot_width_asym_pct": str(api_json.get("hindfoot_width_asym_pct", "")),
        "features_foot_area_proxy_left_cm2": str(api_json.get("foot_area_proxy_left_cm2", "")),
        "features_foot_area_proxy_right_cm2": str(api_json.get("foot_area_proxy_right_cm2", "")),
        "features_pressure_per_area_left": str(api_json.get("pressure_per_area_left", "")),
        "features_pressure_per_area_right": str(api_json.get("pressure_per_area_right", "")),
        "features_bmi_adj_pressure_left": str(api_json.get("bmi_adj_pressure_left", "")),
        "features_bmi_adj_pressure_right": str(api_json.get("bmi_adj_pressure_right", "")),
        "label_arch_type_left": str(api_json.get("arch_type_left", "")),
        "label_arch_type_right": str(api_json.get("arch_type_right", "")),
        "label_asymmetry_flag": str(api_json.get("asymmetry_flag", "")),
        "additionalProp1": {},
    }   


def build_summary_payload(raw_report_json: Dict[str, Any], llm_output: Dict[str, Any]) -> Dict[str, Any]:
    enriched = dict(raw_report_json)
    enriched["llm_prediction"] = llm_output

    prompt = f"""You are a clinical assistant specializing in plantar pressure analysis for diabetic foot risk assessment.

Below is a patient's plantar pressure assessment data in JSON format. The field 'diabetic_risk_label' is a binary ML model prediction where 0 = LOW RISK (no significant diabetic foot risk indicators) and 1 = HIGH RISK (elevated risk of diabetic foot complications, clinical attention recommended). The field 'asymmetry_flag' is binary where 0 = normal pressure symmetry and 1 = abnormal asymmetry detected (pressure difference exceeds 10% threshold). The field 'gender' is binary where 0 = Female and 1 = Male. The fields 'arch_class_left' and 'arch_class_right' are encoded as 0 = cavus (high arch), 1 = normal arch, 2 = flat arch. The fields 'test_condition_wide_based' and 'test_condition_eyes_open' are binary where 1 = condition was applied and 0 = condition was not applied.

Also include the LLM diabetes-risk output in the final clinical summary. Mention predicted_class, probability_diabetes, probability_no_diabetes, and risk_label in a concise clinical manner.

Patient JSON data:
{json.dumps(enriched, indent=2)}

DO:
- Write in clear clinical language suitable for a physiotherapist or clinician
- Interpret all binary and encoded fields using the definitions above
- Highlight the asymmetry flag and its clinical relevance for diabetic foot risk (e.g., ulceration risk due to uneven load distribution)
- Interpret the diabetic risk label in the context of plantar pressure findings
- Include the LLM diabetes-risk output in the final summary
- Base everything strictly on the provided data

DO NOT:
- Include any mention of Small Fiber Neuropathy (SFN)
- Speculate beyond what the data shows
- Diagnose the patient
- Repeat raw numbers without interpretation
- Return any explanation, preamble, or markdown
- Return anything outside the JSON structure below

Return strictly this JSON and nothing else:
{{
  "summary": "<your full diabetic-focused clinical summary here as a single paragraph>"
}}"""
    return {"prompt": prompt}


def call_analysis_api(uploaded_file) -> Dict[str, Any]:
    files = {
        "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")
    }
    response = requests.post(ANALYSIS_API_URL, files=files, timeout=API_TIMEOUT)
    response.raise_for_status()
    return response.json()


def call_llm_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    response = requests.post(LLM_API_URL, json=payload, timeout=API_TIMEOUT)
    response.raise_for_status()
    return response.json()


def call_summary_api(payload: Dict[str, Any]) -> Dict[str, Any]:
    response = requests.post(SUMMARY_API_URL, json=payload, timeout=API_TIMEOUT)
    response.raise_for_status()
    return response.json()


def metric_card(label: str, value: str):
    st.markdown(
        f"""
        <div style="
            padding: 1rem;
            border: 1px solid rgba(128,128,128,0.2);
            border-radius: 14px;
            background: rgba(250,250,250,0.7);
        ">
            <div style="font-size:0.9rem;color:#6b7280;">{label}</div>
            <div style="font-size:1.35rem;font-weight:700;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================
# Sidebar
# =========================
st.sidebar.title("Upload Report")
uploaded_file = st.sidebar.file_uploader(
    "Upload diabetic / plantar pressure report",
    type=["pdf", "png", "jpg", "jpeg", "json", "csv"],
)

st.sidebar.markdown("### API Configuration")
st.sidebar.caption("Set these as environment variables before running the app.")
st.sidebar.code(
    "\n".join([
        f"ANALYSIS_API_URL={ANALYSIS_API_URL}",
        f"LLM_API_URL={LLM_API_URL}",
        f"SUMMARY_API_URL={SUMMARY_API_URL}",
    ]),
    language="bash",
)

run_btn = st.sidebar.button("Analyze Report", type="primary", use_container_width=True)


# =========================
# Main UI
# =========================
st.title("🩺 Diabetic Report Analyzer")
st.caption("Upload a report from the sidebar, run the APIs, and view the structured results here.")

if "analysis_output" not in st.session_state:
    st.session_state.analysis_output = None
if "llm_payload" not in st.session_state:
    st.session_state.llm_payload = None
if "llm_output" not in st.session_state:
    st.session_state.llm_output = None
if "summary_output" not in st.session_state:
    st.session_state.summary_output = None
if "error_message" not in st.session_state:
    st.session_state.error_message = None

if run_btn:
    st.session_state.error_message = None

    if not uploaded_file:
        st.session_state.error_message = "Please upload a report file first."
    else:
        try:
            with st.spinner("Calling analysis API..."):
                analysis_output = call_analysis_api(uploaded_file)
                st.session_state.analysis_output = analysis_output

            with st.spinner("Transforming payload for LLM API..."):
                llm_payload = transform_for_llm(analysis_output)
                st.session_state.llm_payload = llm_payload

            with st.spinner("Calling LLM prediction API..."):
                llm_output = call_llm_api(llm_payload)
                st.session_state.llm_output = llm_output

            with st.spinner("Calling summary API..."):
                summary_payload = build_summary_payload(analysis_output, llm_output)
                summary_output = call_summary_api(summary_payload)
                st.session_state.summary_output = summary_output

        except requests.HTTPError as e:
            body = ""
            try:
                body = e.response.text
            except Exception:
                pass
            st.session_state.error_message = f"HTTP error: {e}. Response: {body}"
        except Exception as e:
            st.session_state.error_message = f"Unexpected error: {e}"

if st.session_state.error_message:
    st.error(st.session_state.error_message)

analysis_output = st.session_state.analysis_output
llm_payload = st.session_state.llm_payload
llm_output = st.session_state.llm_output
summary_output = st.session_state.summary_output

if analysis_output:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Patient ID", safe_str(analysis_output.get("patient_id", "-")))
    with c2:
        metric_card("Case ID", safe_str(analysis_output.get("case_id", "-")))
    with c3:
        metric_card("Age / Gender", f"{safe_str(analysis_output.get('age', '-'))} / {gender_to_label(analysis_output.get('gender'))}")
    with c4:
        metric_card("BMI", safe_str(analysis_output.get("bmi", "-")))

    tab1, tab2, tab3, tab4 = st.tabs([
        "Clinical Summary",
        "LLM Prediction",
        "Analysis JSON",
        "LLM Payload",
    ])

    with tab1:
        st.subheader("Final Summary")
        if summary_output:
            final_summary = summary_output.get("final_summary") or summary_output.get("summary") or "No summary returned."
            st.write(final_summary)
        else:
            st.info("Summary not available yet.")

        st.divider()
        st.subheader("Prediction Snapshot")
        if llm_output:
            a, b, c, d = st.columns(4)
            with a:
                st.metric("Predicted Class", safe_str(llm_output.get("predicted_class", "-")))
            with b:
                st.metric("Diabetes Probability", safe_str(llm_output.get("probability_diabetes", "-")))
            with c:
                st.metric("No Diabetes Probability", safe_str(llm_output.get("probability_no_diabetes", "-")))
            with d:
                st.metric("Risk Label", safe_str(llm_output.get("risk_label", "-")))
        else:
            st.info("LLM output not available yet.")

    with tab2:
        st.subheader("LLM API Output")
        if llm_output:
            st.json(llm_output)
        else:
            st.info("No LLM output available.")

    with tab3:
        st.subheader("Analysis API Output")
        st.json(analysis_output)

    with tab4:
        st.subheader("Transformed Payload Sent to LLM")
        if llm_payload:
            st.json(llm_payload)
        else:
            st.info("LLM payload not available.")
else:
    st.info("No report processed yet. Upload a file from the sidebar and click Analyze Report.")

    st.markdown("### Expected flow")
    st.markdown(
        """
        1. Upload report in sidebar.  
        2. Analysis API returns plantar-pressure JSON.  
        3. App converts it into the LLM input schema.  
        4. LLM API returns diabetes prediction output.  
        5. Summary API receives original report data plus LLM output.  
        6. Main screen shows final summary and prediction details.
        """
    )
