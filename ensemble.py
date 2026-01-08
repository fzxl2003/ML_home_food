import argparse
import os
import numpy as np
import pandas as pd

from model1 import train as model1_train
from model2 import train as model2_train
from model3 import train as model3_train
from model1_1 import train as model1_1_train
from model2_1 import train as model2_1_train
from model3_1 import train as model3_1_train
# from model4 import train as model4_train
import multiprocessing as mp
import time

def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_path', type=str, default='./submission_ensemble.csv')
    parser.add_argument('--disagreement_output_path', type=str, default='./disagreement_stats.csv')
    parser.add_argument('--disagree_weight_threshold', type=float, default=None)
    parser.add_argument('--disagree_count_threshold', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args(argv)


def build_model_args(parse_fn, output_path):
    args = parse_fn([])
    args.output_path = output_path
    if getattr(args, 'log_dir', None):
        args.log_dir = os.path.join(args.log_dir, os.path.basename(output_path).split('.')[0])
    return args




def weighted_vote(*results):

    total_size = max(1, sum(res.get('train_size', 0) for res in results))
    weights = [
        res['train_accuracy'] * (res.get('train_size', 0) / total_size)
        for res in results
    ]

    test_length = len(results[0]['test_ids'])

    fused_labels = []
    disagreements = []
    for idx in range(test_length):
        label_scores = {}
        model_outputs = []
        for res, weight in zip(results, weights):
            label = res['predict_label'][idx]
            prob = res['test_probabilities'][idx]
            label_scores[label] = label_scores.get(label, 0.0) + prob * weight

            model_outputs.append({
                'label': label,
                'probability': float(prob),
                'weight': float(weight),
            })

        best_label = max(label_scores.items(), key=lambda kv: kv[1])[0]
        fused_labels.append(best_label)

        mismatch_count = 0
        mismatch_weight_sum = 0.0
        for res, weight in zip(results, weights):
            if res['predict_label'][idx] != best_label:
                mismatch_count += 1
                prob = res['test_probabilities'][idx]
                mismatch_weight_sum += weight * prob

        disagreements.append({
            'mismatch_count': mismatch_count,
            'mismatch_weight_sum': mismatch_weight_sum,
            'model_outputs': model_outputs,
        })

    return np.array(fused_labels), disagreements


def main(argv=None):
    args = parse_args(argv)
    model_run = [
        ('model1', model1_train), ('model2', model2_train), ('model3', model3_train),
        ('model1_1', model1_1_train), ('model2_1', model2_1_train), ('model3_1', model3_1_train)
    ]

    manager = mp.Manager()
    results = manager.dict()
    exceptions = manager.dict()

    def _run_model_proc(key, module, results_dict, exc_dict):
        try:
            print(f'start {key}')
            results_dict[key] = module.main(return_outputs=True)
        except Exception as e:
            exc_dict[key] = repr(e)

    procs = []
    for key, module in model_run:
        p = mp.Process(target=_run_model_proc, args=(key, module, results, exceptions))
        p.start()
        procs.append(p)
        time.sleep(5)

    for p in procs:
        p.join()

   

    results = dict(results)

    fused_labels, disagreements = weighted_vote(*results.values())
    result1 = results.get('model1')
    submission = pd.DataFrame({'id': result1['test_ids'], 'cuisine': fused_labels})
    submission.to_csv(args.output_path, index=False)
    print(f"end result path: {args.output_path}")

    if args.disagreement_output_path:
        rows = []
        for test_id, fused_label, disagree in zip(result1['test_ids'], fused_labels, disagreements):
            if disagree['mismatch_count'] == 0:
                continue

            if args.disagree_count_threshold is not None and disagree['mismatch_count'] < args.disagree_count_threshold:
                continue

            if args.disagree_weight_threshold is not None and disagree['mismatch_weight_sum'] < args.disagree_weight_threshold:
                continue

            rows.append({
                'id': test_id,
                'ensemble_label': fused_label,
                'mismatch_count': disagree['mismatch_count'],
                'mismatch_weight_sum': disagree['mismatch_weight_sum'],
            })

            for idx, model_output in enumerate(disagree.get('model_outputs', []), start=1):
                rows[-1][f'model{idx}_label'] = model_output.get('label')
                rows[-1][f'model{idx}_probability'] = model_output.get('probability')

        if rows:
            disagreement_df = pd.DataFrame(rows)
            disagreement_df.to_csv(args.disagreement_output_path, index=False)
            print(f"disagreement result path: {args.disagreement_output_path}")
      


if __name__ == '__main__':
    main()
