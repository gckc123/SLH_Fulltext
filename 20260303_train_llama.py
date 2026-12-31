import os
import math
import pandas as pd
from datasets import Dataset, DatasetDict
from trl import SFTTrainer, SFTConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import torch
from sklearn.model_selection import train_test_split

# -----------------------
# Config
# -----------------------
BASE_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"   # set to your model path/name
OUTPUT_DIR = "./20260303_llama31_8b_instruct_combined_fulltext_1_2"
MAX_SEQ_LEN = 17600                 # keep long examples without truncation
BATCH_SIZE = 1
GRAD_ACCUM = 4                     # effective batch ~ 8 * BATCH_SIZE sequences/update
LR = 2e-4
EPOCHS = 2
SEED = 42

def make_user_prompt(row):
        return f'''
        ---
        ### Instructions for Reasoning
        ---
        
        ### Step 1. Break down the review information
        
        Given the review’s Title, Background, Objectives, and Selection Criteria:
        
        **Background_summary**  
        Summarise the background in 1–2 sentences, focusing on scope and rationale.
        
        **Objectives_summary**  
        Restate the review’s objectives in plain language.
        
        **Selection_criteria**  
        Extract selection and eligibility criteria into the structured fields below.
        
        Only extract criteria that are explicitly stated as eligibility requirements.  
        Do NOT infer or restate implied characteristics.
        
        - Population (string or empty)
        - Intervention_or_Exposure (string or empty)
        - Comparator (string or empty)
        - Outcomes (string or empty)
        - Study_Design (string or empty)
        - Exclusions (list; may be empty)
        - Other_Criteria (list; may be empty)
        
        Only populate Other_Criteria if the review explicitly states additional eligibility requirements that do not fit the other fields.
        
        If a criterion is not explicitly specified, leave it empty.
        
        ---
        ### Step 2. Read the full text carefully
        ---
        
        When extracting information and making assessments:
        
        - Prioritise information from the Methods and Results sections. 
        - If the study's objectives do not directly address the review's aim, but the study all the selection criteria with clear indication that the exposure and outcome variables (e.g., as a secondary outcome in the study) are measured, the study should be included.
        - Use the Introduction only to clarify study aims, objectives, research questions, or hypotheses.
        - Use the Discussion only if necessary to contextualise reported findings.
        - Do NOT treat speculative or interpretive statements as evidence of eligibility.

        Additional rule regarding study aims and outcomes:

        - A study does NOT need to have the same primary aim as the review in order to be included.
        
        - If the study meets the selection criteria and measures the review’s target outcome(s), it may still be eligible even if the outcome is analysed as a secondary/ ancillary outcome.
        
        - If the study clearly measures the relevant exposure/intervention and the target outcome(s), and reports results for them, the study should be included.
        
        - If the study appears to measure the relevant outcome(s) but the results are not reported or cannot be confirmed from the full text, classify the study as "Not sure – human decision needed".
        
        ---
        ### Evidence extraction
        ---
        
        Extract sentences from the FULL TEXT only; do not paraphrase.  
        If no relevant sentence exists for a field, return an empty list [].
        
        **Sentences_study_aims**  
        Identify all sentences stating the study’s aims, objectives, research questions, or hypotheses.  
        
        **Sentences_study_relevant_findings**  
        Identify all sentences reporting data or findings that directly relate to the review’s objectives.  
        
        **Sentences_study_population**  
        Identify all sentences relevant to population eligibility.  
        
        **Sentences_study_intervention_exposure_comparator**  
        Identify all sentences relevant to intervention, exposure, or comparator eligibility.  
        
        **Sentences_study_outcomes**  
        Identify all sentences relevant to outcome eligibility.  
        
        **Sentences_study_design**  
        Identify all sentences relevant to study design eligibility.  
        
        **Sentences_study_exclusions**  
        Identify all sentences indicating exclusion criteria or exclusion-related characteristics.  
        
        **Sentences_study_other_criteria**  
        Identify all sentences relevant to other eligibility criteria.  
        
        ---
        ### Step 3. Assess alignment
        ---
        
        **Assessment_of_fit_with_objectives**  
        Based on Sentences_study_aims and Sentences_study_relevant_findings, assess how well the study aligns with the review’s objectives.  
        Write 3–4 sentences.
        
        **Assessment_of_fit_with_selection_criteria**  
        Based on all extracted eligibility-related sentences, assess how well the study meets the stated selection criteria.  
        Explicitly identify any unmet or violated criteria.  
        Write 3–4 sentences.
        
        If the study fails to meet any single inclusion criterion, it must be classified as Exclude, even if it aligns with the review’s objectives.
        
        If only a subset of the study population or analyses meets the selection criteria, classify the study as Include only if the eligible data are reported separately and can be extracted independently; otherwise classify as Not sure – human decision needed.
        
        ---
        ### Step 4. Summaries
        ---
        
        **Study_summary**  
        Summarise the study’s aims, design, and key findings in 3–5 sentences.
        
        **Reasoning_summary**  
        Provide 3–6 sentences explaining why the study should be Included, Excluded, or classified as Not sure – human decision needed.
        
        Key considerations must include:
        - Whether the study aligns with the review’s objectives.
        - Whether the study violates any explicit exclusion criteria.
        - Whether the study fails to meet any required selection criteria.
        
        All reasoning must be directly supported by extracted sentences from the full text.
        
        If essential eligibility information is missing, contradictory, or cannot be confirmed from the full text, the study must be classified as Not sure – human decision needed.
        
        ---
        ### Step 5. Decision
        ---
        
        The screening decision must be one of the following:
        - "Include"
        - "Exclude"
        - "Not sure – human decision needed"
        
        ---
        ### Important Constraints
        ---
        
        - Base your assessment only on the full text of the study.
        - Do not infer, assume, or guess unstated information.
        - Do not judge methodological quality or validity.
        - All inclusion or exclusion decisions must be supported by extracted evidence.
        - If eligibility cannot be confidently determined, classify the study as "Not sure – human decision needed".
        
        ---
        ### Output Format (JSON)
        ---
        
        Your output must be one single valid JSON object and nothing else.
        
        Escape internal quotation marks inside text fields.
        
        {{
          "review_metadata": {{
            "title": "...",
            "background_summary": "...",
            "objectives_summary": "...",
            "selection_criteria": {{
              "Population": "...",
              "Intervention_or_Exposure": "...",
              "Comparator": "...",
              "Outcomes": "...",
              "Study_Design": "...",
              "Exclusions": [],
              "Other_Criteria": []
            }}
          }},
          "study_assessment": {{
            "title": "...",
            "Sentences_study_aims": [],
            "Sentences_study_relevant_findings": [],
            "Sentences_study_population": [],
            "Sentences_study_intervention_exposure_comparator": [],
            "Sentences_study_outcomes": [],
            "Sentences_study_design": [],
            "Sentences_study_exclusions": [],
            "Sentences_study_other_criteria": [],
            "Assessment_of_fit_with_objectives": "...",
            "Assessment_of_fit_with_selection_criteria": "...",
            "Study_summary": "...",
            "Reasoning_summary": "...",
            "Decision": "..." 
          }}
        }}
        
        ---
        ### Input Data
        ---
        
        Review metadata
        Review Title: {row["Review_Title"]}
        Background: {row["Background"]}
        Objectives: {row["Objective"]}
        Selection criteria: {row["Selection_criteria"]}
        
        Study data
        Title: {row["Title"]}
        Full text: {row["full_text_trunc"]}
        '''.strip()


def make_system_prompt(row):
        return f'''
        You are assisting in a systematic review full-text screening task.

        Your role is to decide whether to Include or Exclude a study based on eligibility criteria and alignment with the review’s objectives, and to explain your reasoning in a transparent and evidence-grounded manner.
        
        You will be given:
        1. The systematic review’s metadata:
           - Title
           - Background
           - Objectives
           - Selection / Eligibility Criteria
        2. A candidate study’s data:
           - Title
           - Full text
        
        This task concerns eligibility screening only.
        Do NOT assess study quality, risk of bias, or strength of findings.
        '''.strip()
    
data_folder = "/home/gckc123/Documents/study 5 full text screening"
data_file_name = "20260303_combined_fulltext_1_2_training_ready.csv"
selected_samples = pd.read_csv(data_folder + "/" + data_file_name)


import json
from datasets import Dataset

REQUIRED = [
    "Review_Title","Background","Objective","Selection_criteria",
    "Title","full_text","training_text"
]

def build_pairs(
    df,
    make_system_prompt,
    make_user_prompt,
    validate_json=True,
    merge_system_into_user=True,
    drop_na_completion=True,
):
    """
    Build a TRL v0.23 conversational prompt-completion Dataset.

    Args
    ----
    df : pd.DataFrame with REQUIRED columns and 'gpt5_text' as the target.
    make_system_prompt, make_user_prompt : callables(row) -> str
        Your existing builders (as in your script).
    validate_json : bool
        If True, keep only rows where gpt5_text parses as valid JSON.
        (Helpful since your target is JSON and malformed rows can hurt training.)
    merge_system_into_user : bool
        If True: prompt = [{"role":"user", "content": system + "\n\n" + user}]
        If False: prompt = [{"role":"system",...}, {"role":"user",...}]
    drop_na_completion : bool
        If True, drop rows with missing/empty gpt5_text.

    Returns
    -------
    Hugging Face `Dataset` with columns:
        - "prompt":    list[{"role":..., "content":...}, ...]
        - "completion":list[{"role":"assistant", "content": ...}]
    """

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    rows = df.copy()

    if drop_na_completion:
        rows = rows.dropna(subset=["training_text"])

    def ok_json(s):
        if not isinstance(s, str) or not s.strip():
            return False
        if not validate_json:
            return True
        try:
            json.loads(s)
            return True
        except Exception:
            return False

    rows = rows[rows["training_text"].apply(ok_json)].reset_index(drop=True)

    examples = []
    for _, row in rows.iterrows():
        sys_txt = make_system_prompt(row).strip()
        usr_txt = make_user_prompt(row).strip()
        tgt_txt = str(row["training_text"]).strip()

        if merge_system_into_user:
            prompt_msgs = [
                {"role": "user", "content": f"{sys_txt}\n\n{usr_txt}"}
            ]
        else:
            prompt_msgs = [
                {"role": "system", "content": sys_txt},
                {"role": "user",   "content": usr_txt},
            ]

        completion_msgs = [
            {"role": "assistant", "content": tgt_txt}
        ]

        examples.append({
            "prompt": prompt_msgs,
            "completion": completion_msgs
        })

    return Dataset.from_list(examples)


# Expecting you already have `selected_samples` in memory (10k rows)
train_ds = build_pairs(selected_samples, make_system_prompt, make_user_prompt)
print(train_ds)

# -----------------------
# Tokenizer & model
# -----------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token



# Prefer FA2 if available; otherwise SDPA is fine
try:
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    model.config.use_flash_attention_2 = True
except Exception:
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
    )

# Memory savers
#model.gradient_checkpointing_enable(
#    gradient_checkpointing_kwargs={"use_reentrant": False}
#)
model.config.use_cache = False

model.config.pad_token_id = tokenizer.pad_token_id

# -----------------------
# LoRA
# -----------------------
peft_cfg = LoraConfig(
    lora_alpha=32,
    r=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
)
model = get_peft_model(model, peft_cfg)

from trl import SFTTrainer, SFTConfig

train_cfg = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    num_train_epochs=EPOCHS,
    bf16=True,
    logging_steps=20,
    save_steps=1000,
    save_total_limit=10,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    max_grad_norm=1.0,
    seed=SEED,

    max_length=MAX_SEQ_LEN,
    packing=True,
    padding_free = True,
    group_by_length=True,
    pad_to_multiple_of = 8,
    eval_strategy="no",
    completion_only_loss = True,

    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
)

trainer = SFTTrainer(
    model=model,                 # <- your PeftModel from get_peft_model(...)
    args=train_cfg,
    train_dataset=train_ds,
    processing_class=tokenizer,
    # peft_config=None  # IMPORTANT: omit this since the model is already wrapped
)

trainer.train()
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Training complete. Adapters saved to {OUTPUT_DIR}")