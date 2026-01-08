import argparse
import json
from pathlib import Path


import pandas as pd
import requests

import torch
from tqdm import tqdm
import time

default_prompt_dir = Path("prompts/llm_resolution")
default_test_path = Path("data/test.json")
default_train_path = Path("data/train.json")

batch_size = 3


def parse_args(argv = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ensemble_submission", default='./submission_ensemble.csv')
    parser.add_argument("--disagreement_csv", default='./disagreement_stats.csv')
    parser.add_argument("--output_submission", default="submission_llm.csv")
    parser.add_argument("--output_disagreement", default="disagreement_stats_llm_progress.csv")
    parser.add_argument("--model", default="deepseek-r1:32b")
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--ollama_url", default="http://127.0.0.1:8002/api/chat")
    parser.add_argument("--prompt_dir", type=Path, default=default_prompt_dir)
    parser.add_argument("--max_tokens", type=int, default=256)
    return parser.parse_args(list(argv) if argv is not None else None)


def load_prompt_templates(prompt_dir, allowed_cuisines):
    system_template = (prompt_dir / "system_prompt.txt").read_text(encoding="utf-8")
    user_template = (prompt_dir / "user_prompt_template.txt").read_text(encoding="utf-8")
    system_content = system_template.format(allowed_cuisines=", ".join(allowed_cuisines))
    return system_content, user_template


def load_allowed_cuisines(train_path):
    records = json.loads(train_path.read_text(encoding="utf-8"))
    cuisines = sorted({item["cuisine"] for item in records})
    return cuisines


def load_test_ingredients(test_path):
    records = json.loads(test_path.read_text(encoding="utf-8"))
    return {int(item["id"]): item.get("ingredients", []) for item in records}


def build_model_vote_lines(row):
    parts = []
    for col in sorted([c for c in row.index if c.endswith("_label")]):
        prefix = col[:-6]
        label = row[col]
        prob_col = f"{prefix}_probability"
        probability = row.get(prob_col)
        if pd.isna(probability):
            parts.append(f"- {prefix}: {label}")
        else:
            parts.append(f"- {prefix}: {label} @ {float(probability):.4f}")
    return "\n".join(parts)


def format_user_prompt(template, sample_id, ingredients, ensemble_label, model_votes):
    ingredients_text = ", ".join(ingredients)
    return template.format(
        sample_id=sample_id,
        ingredients=ingredients_text,
        ensemble_label=ensemble_label,
        model_votes=model_votes,
    )


def call_llm( model, system_content, user_content, temperature, max_tokens,  ollama_url):
    try:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        resp = requests.post(ollama_url, json=payload, timeout=120)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        message = data.get("message") or data.get("messages", [{}])[-1]
        return (message or {}).get("content", "")
    except Exception as e:
        return ""


def parse_llm_json(raw_text):
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    snippet = raw_text[start : end + 1]
    try:
        return json.loads(snippet)
    except Exception:
        return {}


def update_submission_labels(submission_df, decisions, id_column = "id"):
    submission_df = submission_df.copy()
    submission_df[id_column] = submission_df[id_column].astype(int)
    submission_df["cuisine"] = submission_df[id_column].map(decisions).fillna(submission_df["cuisine"])
    submission_df["cuisine"] = submission_df["cuisine"].astype(str)
    return submission_df


def save_intermediate_results(args, submission_df_original, disagreement_df_updated, llm_decisions):
    disagreement_df_updated.to_csv(args.output_disagreement, index=False)
    final_submission = update_submission_labels(submission_df_original, llm_decisions)
    final_submission.to_csv(args.output_submission, index=False)


def main(argv = None) :
    args = parse_args(argv)

    submission_df_original = pd.read_csv(args.ensemble_submission)
    submission_df_original['id'] = submission_df_original['id'].astype(int)

    disagreement_df_original = pd.read_csv(args.disagreement_csv)
    disagreement_df_original['id'] = disagreement_df_original['id'].astype(int)

    allowed_cuisines = load_allowed_cuisines(default_train_path)
    system_content, user_template = load_prompt_templates(args.prompt_dir, allowed_cuisines)
    ingredients_lookup = load_test_ingredients(default_test_path)

    llm_decisions = {}

    progress_file = Path(args.output_disagreement)
    if progress_file.exists():
        print(f"断点文件 {progress_file} 存在，尝试加载继续处理。")
        processed_disagreement_df = pd.read_csv(progress_file)
        processed_disagreement_df['id'] = processed_disagreement_df['id'].astype(int)

        if "llm_label" in processed_disagreement_df.columns:
            processed_samples_df = processed_disagreement_df[processed_disagreement_df["llm_label"].notna()]
            processed_ids = set(processed_samples_df["id"])
            llm_decisions = dict(zip(processed_samples_df["id"], processed_samples_df["llm_label"].astype(str)))
            disagreement_df_to_process = disagreement_df_original[
                ~disagreement_df_original["id"].isin(processed_ids)
            ].copy()
            disagreement_df_base = processed_disagreement_df.copy()
        else:
            disagreement_df_to_process = disagreement_df_original.copy()
            disagreement_df_base = disagreement_df_original.copy()
    else:
        disagreement_df_to_process = disagreement_df_original.copy()
        disagreement_df_base = disagreement_df_original.copy()

    current_batch_results = []
    batch_counter = 0

    tqdm_iterator = tqdm(
        disagreement_df_to_process.iterrows(),
        total=len(disagreement_df_to_process),
        desc="Processing remaining disagreements",
        unit="sample"
    )

    for idx, (original_index, row) in enumerate(tqdm_iterator):
        sample_id = int(row["id"])
        ensemble_label = row["ensemble_label"]
        model_votes = build_model_vote_lines(row)
        ingredients = ingredients_lookup.get(sample_id, [])

        user_content = format_user_prompt(
            template=user_template,
            sample_id=sample_id,
            ingredients=ingredients,
            ensemble_label=ensemble_label,
            model_votes=model_votes,
        )

        max_attempts = 2
        parsed = None
        attempts_texts = []
        for attempt in range(max_attempts):
            text = call_llm(
                model=args.model,
                system_content=system_content,
                user_content=user_content,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                ollama_url=args.ollama_url,
            )
            if not text:
                time.sleep(1)
            attempts_texts.append(text)
            parsed = parse_llm_json(text)
            if parsed:
                break

        combined_output = "\n---LLM RETRY SEPARATOR---\n".join([t for t in attempts_texts if t])

        llm_label = ensemble_label
        if parsed is not None:
            candidate_label = parsed.get("cuisine", ensemble_label)
            if candidate_label in allowed_cuisines:
                llm_label = candidate_label

        llm_decisions[sample_id] = llm_label

        current_batch_results.append({
            "id": sample_id,
            "llm_label": llm_label,
            "llm_differs_from_ensemble": 1 if llm_label != ensemble_label else 0,
            "llm_output": combined_output,
        })

        batch_counter += 1

        if batch_counter % batch_size == 0:
            tqdm_iterator.set_description(f"Saving intermediate results for batch {batch_counter // batch_size}")
            current_batch_df = pd.DataFrame(current_batch_results)
            current_batch_df['id'] = current_batch_df['id'].astype(int)

            disagreement_df_base.set_index('id', inplace=True)
            current_batch_df.set_index('id', inplace=True)
            disagreement_df_base.update(current_batch_df[['llm_label', 'llm_differs_from_ensemble', 'llm_output']])
            disagreement_df_base.reset_index(inplace=True)

            save_intermediate_results(
                args,
                submission_df_original,
                disagreement_df_base,
                llm_decisions,
            )

            current_batch_results = []

    if len(current_batch_results) > 0:
        tqdm_iterator.set_description("Saving remaining results")

        current_batch_df = pd.DataFrame(current_batch_results)
        current_batch_df['id'] = current_batch_df['id'].astype(int)

        disagreement_df_base.set_index('id', inplace=True)
        current_batch_df.set_index('id', inplace=True)
        disagreement_df_base.update(current_batch_df[['llm_label', 'llm_differs_from_ensemble', 'llm_output']])

        disagreement_df_base.reset_index(inplace=True)

        save_intermediate_results(
            args,
            submission_df_original,
            disagreement_df_base,
            llm_decisions,
        )

    print("\n" + "="*50)
    print(f"共处理 {len(llm_decisions)} 个样本。")
    print(f"end llm result {args.output_submission}")
    print(f"disagreement llm result {args.output_disagreement}")


if __name__ == "__main__":
    main()
