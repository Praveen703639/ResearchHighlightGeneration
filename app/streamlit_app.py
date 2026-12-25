import hashlib

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.predictor import ResearchHighlightPredictor
from src.inference.pdf_extractor import (
    extract_pdf_text,
    PDFExtractionError,
)


st.set_page_config(
    page_title="Research Highlight Generator",
    page_icon="📚",
    layout="centered",
)

st.title("📚 Research Highlight Generator")
st.write(
    "Generate concise research highlights from scientific papers "
    "using our fine-tuned FLAN-T5-small model."
)

st.caption(
    "Research project | SciTLDR-A fine-tuned transformer model"
)


@st.cache_resource(show_spinner="Loading fine-tuned model...")
def load_predictor():
    return ResearchHighlightPredictor()


try:
    predictor = load_predictor()
except Exception as exc:
    st.error(f"Could not load the fine-tuned model: {exc}")
    st.stop()


st.success(f"Model loaded successfully on: {predictor.device}")

st.divider()

st.subheader("1. Provide scientific research text")

input_method = st.radio(
    "Choose your input method:",
    ["Paste text", "Upload PDF"],
    horizontal=True,
)

if "source_text" not in st.session_state:
    st.session_state.source_text = ""

if input_method == "Paste text":
    st.session_state.source_text = st.text_area(
        "Paste an abstract or relevant research-paper section:",
        value=st.session_state.source_text,
        height=240,
        placeholder=(
            "Paste your scientific abstract, introduction, "
            "methodology or results here..."
        ),
        key="manual_text_input",
    )

else:
    uploaded_file = st.file_uploader(
        "Upload a text-based scientific research PDF",
        type=["pdf"],
        help="Maximum upload size: 20 MB.",
    )

    if uploaded_file is not None:
        pdf_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(pdf_bytes).hexdigest()

        if len(pdf_bytes) > 20 * 1024 * 1024:
            st.error("PDF exceeds the 20 MB upload limit.")

        elif st.session_state.get("loaded_pdf_hash") != file_hash:
            try:
                with st.spinner("Extracting PDF text..."):
                    result = extract_pdf_text(pdf_bytes)

                st.session_state.source_text = result["text"]
                st.session_state.loaded_pdf_hash = file_hash

                st.success("PDF text extracted successfully.")

                col1, col2, col3 = st.columns(3)

                col1.metric("Pages", result["page_count"])
                col2.metric("Characters", result["character_count"])
                col3.metric("Pages with text", result["nonempty_pages"])

            except PDFExtractionError as exc:
                st.error(str(exc))
                st.stop()

        st.text_area(
            "Extracted text (editable):",
            height=300,
            key="pdf_text_input",
            value=st.session_state.source_text,
        )

        if "pdf_text_input" in st.session_state:
            st.session_state.source_text = st.session_state.pdf_text_input


source_text = st.session_state.source_text

st.divider()

st.subheader("2. Review input length")

if source_text.strip():
    model_input = predictor.PREFIX + " ".join(source_text.split())

    tokenized = predictor.tokenizer(
        model_input,
        add_special_tokens=True,
        truncation=False,
    )

    token_count = len(tokenized["input_ids"])
    effective_count = min(token_count, predictor.MAX_SOURCE_LENGTH)

    col1, col2 = st.columns(2)

    col1.metric("Input tokens", token_count)
    col2.metric(
        "Tokens processed by model",
        effective_count,
    )

    if token_count > predictor.MAX_SOURCE_LENGTH:
        st.warning(
            f"The input contains {token_count} tokens, but the model "
            f"supports {predictor.MAX_SOURCE_LENGTH}. Only the first "
            f"{predictor.MAX_SOURCE_LENGTH} tokens will be processed. "
            "For better results, select the abstract or relevant "
            "research section."
        )
    else:
        st.success("The complete input fits within the model token limit.")

else:
    st.info("Provide research text to see its token count.")

st.divider()

st.subheader("3. Generate research highlight")

if st.button(
    "✨ Generate Research Highlight",
    type="primary",
    use_container_width=True,
):
    if not source_text.strip():
        st.warning("Please provide research text first.")
    else:
        try:
            with st.spinner("Generating research highlight..."):
                prediction = predictor.generate(source_text)

            if not prediction:
                st.warning("The model returned an empty prediction.")
            else:
                st.session_state.generated_prediction = prediction

        except Exception as exc:
            st.error(f"Generation failed: {exc}")


if st.session_state.get("generated_prediction"):
    st.divider()
    st.subheader("Generated Research Highlight")

    st.info(st.session_state.generated_prediction)

    st.download_button(
        "⬇️ Download Highlight",
        data=st.session_state.generated_prediction,
        file_name="research_highlight.txt",
        mime="text/plain",
        use_container_width=True,
    )

    st.caption(
        "This highlight is generated by an AI model. "
        "Please verify its accuracy against the original paper."
    )

st.divider()

st.caption(
    "Powered by FLAN-T5-small | Fine-tuned on SciTLDR-A"
)
