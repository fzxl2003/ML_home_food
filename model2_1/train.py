import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import load_and_preprocess_data
from .model import CuisineClassifier_MLP
import time
from torch.utils.tensorboard import SummaryWriter
def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_path', type=str, default='data/train.json')
    parser.add_argument('--test_path', type=str, default='data/test.json')
    parser.add_argument('--model_path', type=str, default='./models/model2_1_'+time.strftime("%Y%m%d-%H%M%S")+'.pth')
    parser.add_argument('--output_path', type=str, default='./results/model2_1_'+time.strftime("%Y%m%d-%H%M%S")+'.csv')
    parser.add_argument('--device', type=str, default='cuda:0')

    parser.add_argument('--do_train', action='store_true', default=True)
    parser.add_argument('--load_model', action='store_true')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=64)

    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--log_dir', type=str, default='./runs/food_model2_1')



    return parser.parse_args(argv)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)


def evaluate_accuracy(model, dataloader, device):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    return accuracy_score(all_labels, all_preds)






def train_model(model, dataloader, criterion, optimizer, device, epochs, writer=None):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}', unit='batch')

        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix(loss=running_loss / (progress_bar.n + 1), refresh=True)
        epoch_loss = running_loss / len(dataloader)
        train_acc = evaluate_accuracy(model, dataloader, device)
        if writer is not None:
            writer.add_scalar('Loss/train', epoch_loss, epoch)
            writer.add_scalar('Accuracy/train', train_acc, epoch)
        print(f"Epoch {epoch+1} 结束, 平均 Loss: {running_loss / len(dataloader):.4f}")


def predict_test(model, dataloader, le, test_ids, device, output_path, return_probabilities = False):
    model.eval()
    predictions = []
    prob_chunks = []

    with torch.no_grad():
        for inputs in tqdm(dataloader, desc="Predicting", unit='batch'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)
            predictions.extend(predicted.cpu().numpy())
            if return_probabilities:
                prob_chunks.append(probs.cpu().numpy())

    predicted_cuisines = le.inverse_transform(predictions)

    submission_df = pd.DataFrame({
        'id': test_ids,
        'cuisine': predicted_cuisines
    })
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        submission_df.to_csv(output_path, index=False)

    if return_probabilities:
        return np.vstack(prob_chunks) if prob_chunks else np.empty((0, len(le.classes_)))


def main(parsed_args=None, return_outputs = False):
    args = parsed_args or parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"device: {device}")

    data = load_and_preprocess_data(args.train_path, args.test_path)
    train_dataset = data['train_dataset']
    test_dataset = data['test_dataset']
    label_encoder = data['label_encoder']
    test_ids = data['test_ids']
    vocab_size = data['input_dim']
    num_classes = data['num_classes']
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = CuisineClassifier_MLP(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim
    ).to(device)
    writer = SummaryWriter(log_dir=args.log_dir)
    if not args.do_train and args.load_model and os.path.exists(args.model_path):
        print(f"loading from {args.model_path}")
        model.load_state_dict(torch.load(args.model_path, map_location=device))
    else:
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

        train_model(model, train_loader, criterion, optimizer, device, args.epochs, writer)
        if args.model_path:
            os.makedirs(os.path.dirname(args.model_path) or '.', exist_ok=True)
            print(f"model saved to {args.model_path}")







    train_acc = evaluate_accuracy(model, train_loader, device)
    print(f"train acc: {train_acc:.4f}")
    writer.add_scalar('Accuracy/train_final', train_acc, args.epochs)
    writer.close()


    probs = predict_test(
            model,
            test_loader,
            label_encoder,
            test_ids,
            device,
            args.output_path,
            return_probabilities=True
        )

    pred_indices = probs.argmax(axis=1)
    pred_labels = label_encoder.inverse_transform(pred_indices)
    pred_max_probs = probs[np.arange(len(pred_indices)), pred_indices]

    if return_outputs:
        return {
            'train_accuracy': train_acc,
            'train_size': len(train_dataset),
            'test_probabilities': pred_max_probs,
            'test_ids': np.array(data['test_ids']),
            'predict_label': pred_labels,
            'label_encoder': data['label_encoder'],
            'classes': np.array(data['label_encoder'].classes_)
        }


if __name__ == '__main__':
    main()
