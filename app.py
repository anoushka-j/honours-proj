# app_dashboard.py

import streamlit as st
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from torch.nn.functional import softmax
from transformers import (
    BertTokenizer, BertForMaskedLM,
    RobertaTokenizer, RobertaForMaskedLM,
    DistilBertTokenizer, DistilBertForMaskedLM,
    GPT2Tokenizer, GPT2LMHeadModel,
    T5Tokenizer, T5ForConditionalGeneration
)
import re
import plotly.express as px


# ======================================
# Helper: Analogy Evaluator
# ======================================
class AnalogyEvaluator:
    def __init__(self, top_k=10):
        self.top_k = top_k
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.models = {
            "BERT": {
                "tokenizer": BertTokenizer.from_pretrained("bert-base-uncased"),
                "model": BertForMaskedLM.from_pretrained("bert-base-uncased", output_hidden_states=True).to(self.device),
                "mask_token": "[MASK]"
            },
            "RoBERTa": {
                "tokenizer": RobertaTokenizer.from_pretrained("roberta-base"),
                "model": RobertaForMaskedLM.from_pretrained("roberta-base", output_hidden_states=True).to(self.device),
                "mask_token": "<mask>"
            },
            "DistilBERT": {
                "tokenizer": DistilBertTokenizer.from_pretrained("distilbert-base-uncased"),
                "model": DistilBertForMaskedLM.from_pretrained("distilbert-base-uncased", output_hidden_states=True).to(self.device),
                "mask_token": "[MASK]"
            },
            "GPT-2": {
                "tokenizer": GPT2Tokenizer.from_pretrained("gpt2"),
                "model": GPT2LMHeadModel.from_pretrained("gpt2", output_hidden_states=True).to(self.device),
            },
            "T5": {
                "tokenizer": T5Tokenizer.from_pretrained("t5-small"),
                "model": T5ForConditionalGeneration.from_pretrained("t5-small", output_hidden_states=True).to(self.device),
            }
        }
        self.models["GPT-2"]["tokenizer"].pad_token = self.models["GPT-2"]["tokenizer"].eos_token

    def _filter_predictions(self, predictions, probs):
        filtered = [(w, p) for w, p in zip(predictions, probs) if re.match(r'^[A-Za-z][A-Za-z_-]*$', w)]
        return filtered[:self.top_k]

    def evaluate(self, analogy_text):
        results = {}
        for name, comp in self.models.items():
            tokenizer, model = comp["tokenizer"], comp["model"]

            if name in ["BERT", "RoBERTa", "DistilBERT"]:
                masked = analogy_text.replace("[MASK]", comp["mask_token"])
                inputs = tokenizer(masked, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = model(**inputs)
                logits = outputs.logits
                mask_idx = (inputs["input_ids"] == tokenizer.mask_token_id).nonzero(as_tuple=True)[1]
                probs = softmax(logits[0, mask_idx], dim=-1)
                topk = torch.topk(probs, self.top_k)
                preds = [tokenizer.decode([idx.item()]).strip() for idx in topk.indices[0]]
                confs = [float(p.item()) for p in topk.values[0]]
                filtered = self._filter_predictions(preds, confs)
                if filtered:
                    preds, confs = zip(*filtered)
                results[name] = {
                    "preds": preds, "confs": confs,
                    "hidden": outputs.hidden_states, "inputs": inputs
                }

            elif name == "GPT-2":
                prompt = analogy_text.replace("[MASK]", "")
                inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    outputs = model(**inputs)
                next_logits = outputs.logits[0, -1, :]
                probs = softmax(next_logits, dim=-1)
                topk = torch.topk(probs, self.top_k)
                preds = [tokenizer.decode([idx.item()]).strip() for idx in topk.indices]
                confs = [float(v.item()) for v in topk.values]
                results[name] = {"preds": preds, "confs": confs, "hidden": outputs.hidden_states, "inputs": inputs}

            else:  # T5
                prompt = f"Fill in the blank: {analogy_text.replace('[MASK]', '___')}"
                inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    gen = model.generate(**inputs, max_new_tokens=2)
                decoded = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
                results[name] = {"preds": [decoded], "confs": [1.0], "hidden": None, "inputs": inputs}

        return results


# ======================================
# Visualization Helpers
# ======================================
def plot_confidences(preds, confs, model):
    fig = px.bar(x=preds, y=confs, title=f"Prediction Confidences ({model})",
                 labels={'x': 'Prediction', 'y': 'Confidence'})
    st.plotly_chart(fig, use_container_width=True)


def plot_embeddings(hidden_states, tokenizer, input_ids, model):
    if hidden_states is None: 
        st.info(f"{model} does not support embedding visualization.")
        return
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu())
    embeddings = hidden_states[-1][0].detach().cpu().numpy()

    if len(tokens) < 3:
        st.warning("Not enough tokens for t-SNE, using PCA instead.")
        reducer = PCA(n_components=2)
    else:
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(tokens)-1))
    reduced = reducer.fit_transform(embeddings)

    fig = px.scatter(x=reduced[:, 0], y=reduced[:, 1], text=tokens,
                     title=f"Token Embeddings ({model})")
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, use_container_width=True)


def plot_vector_offset(hidden_states, tokenizer, input_ids, model):
    if hidden_states is None:
        return
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu())
    embeddings = hidden_states[-1][0].detach().cpu().numpy()
    if len(embeddings) < 4:
        return
    n_samples = len(embeddings[:4])
    reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, n_samples - 1))
    reduced = reducer.fit_transform(embeddings[:4])

    fig, ax = plt.subplots()
    ax.quiver(reduced[0,0], reduced[0,1], reduced[1,0]-reduced[0,0], reduced[1,1]-reduced[0,1],
              color='r', angles='xy', scale_units='xy', scale=1)
    ax.quiver(reduced[2,0], reduced[2,1], reduced[3,0]-reduced[2,0], reduced[3,1]-reduced[2,1],
              color='g', angles='xy', scale_units='xy', scale=1)
    for i, t in enumerate(tokens[:4]):
        ax.text(reduced[i,0], reduced[i,1], t)
    ax.set_title(f"Analogy Vector Offsets ({model})")
    st.pyplot(fig)


# ======================================
# Streamlit Dashboard Layout
# ======================================
st.set_page_config(page_title="Compare Mpdels' Performance on Analogy Dashboard", layout="wide")

# Sidebar controls
st.sidebar.title("⚙️ Model Evaluation Settings")
analogy_text = st.sidebar.text_input("Enter analogy prompt (use [MASK]):",
                                     "Pilot is to Airline as Sailor is to [MASK]")
top_k = st.sidebar.slider("Top K Predictions", 3, 15, 5)
models_selected = st.sidebar.multiselect(
    "Select Models to Compare:",
    ["BERT", "RoBERTa", "DistilBERT", "GPT-2", "T5"],
    default=["BERT", "GPT-2"]
)
run_button = st.sidebar.button("🚀 Run Evaluation")

st.title("🔍 Analogy Reasoning Dashboard")

# ---- Run once and store results ----
if run_button:
    evaluator = AnalogyEvaluator(top_k=top_k)
    with st.spinner("Running model evaluations..."):
        results = evaluator.evaluate(analogy_text)
    st.session_state["results"] = results
    st.session_state["evaluator"] = evaluator
    st.success("✅ Evaluation complete!")

# ---- Retrieve results if available ----
if "results" in st.session_state:
    results = st.session_state["results"]
    evaluator = st.session_state["evaluator"]

    selected_model = st.selectbox("Select Model to View:", models_selected)

    if selected_model in results:
        preds, confs = results[selected_model]["preds"], results[selected_model]["confs"]
        st.subheader(f"🧩 {selected_model}")
        st.write("**Top Predictions:**", preds)
        st.write("**Confidences:**", confs)

        col1, col2 = st.columns(2)
        with col1:
            plot_confidences(preds, confs, selected_model)
        with col2:
            plot_embeddings(results[selected_model]["hidden"],
                            evaluator.models[selected_model]["tokenizer"],
                            results[selected_model]["inputs"]["input_ids"],
                            selected_model)

        plot_vector_offset(results[selected_model]["hidden"],
                           evaluator.models[selected_model]["tokenizer"],
                           results[selected_model]["inputs"]["input_ids"],
                           selected_model)
else:
    st.info("👈 Enter an analogy and click **Run Evaluation** to begin.")
